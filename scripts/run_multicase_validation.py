"""
Validação Multi-Caso com Base de Dados Experimental (Horizontal, PipeIncliGL = 0).

Lê `Base de Dados Horizontal.csv`, seleciona 5 casos estratificados válidos
(sem inclinação e com PressureDropGL > 0), executa o pipeline completo no
OpenFOAM (blockMesh -> decomposePar -> interFoam -> reconstructPar) em
`runs/val_<GLDataID>` e salva a comparação CFD vs Experimental vs
Lockhart-Martinelli em `results_multicase.csv`.

Uso:
    python scripts/run_multicase_validation.py
    python scripts/run_multicase_validation.py --end-time 10 --cores 8
"""

import argparse
import contextlib
import csv
import io
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.simulation_config import FluidProps, SimulationConfig
import scripts.generate_mesh as gm
from scripts.post_process import (
    ModeloFasesSeparadasChisholm,
    SAMPLING_END_PCT,
    SAMPLING_START_PCT,
    extract_cfd_gradient_and_holdup,
    extract_yplus,
    get_mesh_cells,
)
from scripts.setup_0 import setup_zero_files
from scripts.setup_constant import setup_constant_files
from scripts.setup_system import setup_system_files

DEFAULT_CSV_PATH = PROJECT_ROOT / "Base de Dados Horizontal.csv"
DEFAULT_OUTPUT_CSV = PROJECT_ROOT / "results_multicase.csv"
RUNS_DIR = PROJECT_ROOT / "runs"

# 5 casos horizontais estratificados válidos (FlowRegimeGL 1 = Smooth, 21 = Wavy)
# cobrindo diferentes velocidades de gás, holdups, pressões e viscosidades de óleo.
DEFAULT_SELECTED_IDS = [
    "26909",  # Stratified Smooth: U_sg=2.93 m/s, U_sl=0.076 m/s, H_L=0.09, dP=7.42 Pa/m
    "26894",  # Stratified Smooth (Baseline): U_sg=3.48 m/s, U_sl=0.040 m/s, H_L=0.08, dP=14.83 Pa/m
    "26926",  # Stratified Smooth (Alta pressão/holdup): U_sg=4.08 m/s, U_sl=0.110 m/s, H_L=0.15, dP=37.08 Pa/m
    "26895",  # Stratified Smooth (Alto U_sg): U_sg=8.69 m/s, U_sl=0.040 m/s, H_L=0.06, dP=37.08 Pa/m
    "21468",  # Stratified Wavy (Óleo viscoso): U_sg=3.86 m/s, U_sl=0.027 m/s, H_L=0.20, dP=89.00 Pa/m
]

CSV_FIELDNAMES = [
    "GLDataID",
    "FlowRegimeGL",
    "PipeDia_m",
    "U_sg_m_s",
    "U_sl_m_s",
    "Rho_G_kg_m3",
    "Mu_G_Pa_s",
    "Rho_L_kg_m3",
    "Mu_L_Pa_s",
    "Sigma_N_m",
    "Pressure_Pa",
    "Cells",
    "EndTime_s",
    "Grad_P_Exp_Pa_m",
    "Grad_P_CFD_Pa_m",
    "Erro_Grad_P_CFD_pct",
    "Grad_P_LM_Pa_m",
    "Erro_Grad_P_LM_pct",
    "Holdup_Exp",
    "Holdup_CFD",
    "Erro_Holdup_CFD_pct",
    "Holdup_LM",
    "yPlus_Min",
    "yPlus_Max",
    "yPlus_Avg",
    "WallTime_s",
    "Status",
]


def get_openfoam_env() -> dict:
    """Retorna o ambiente do processo com OpenFOAM carregado."""
    env = os.environ.copy()
    if "WM_PROJECT_DIR" in env:
        return env

    bashrc_candidates = [
        "/opt/openfoam11/etc/bashrc",
        "/opt/openfoam10/etc/bashrc",
        "/usr/lib/openfoam/openfoam2312/etc/bashrc",
        "/usr/lib/openfoam/openfoam2406/etc/bashrc",
    ]
    for bashrc in bashrc_candidates:
        if os.path.exists(bashrc):
            cmd = f"source {bashrc} > /dev/null 2>&1 && env"
            res = subprocess.run(
                ["bash", "-c", cmd], capture_output=True, text=True, check=False
            )
            if res.returncode == 0:
                for line in res.stdout.splitlines():
                    if "=" in line:
                        k, v = line.split("=", 1)
                        env[k] = v
                return env
    return env


def run_cmd(
    cmd: list[str],
    cwd: Path,
    env: dict,
    log_file: Path | None = None,
    label: str | None = None,
) -> None:
    """Executa um comando no diretório do caso e opcionalmente grava o log."""
    print(f"  - {label or ' '.join(cmd)}", flush=True)
    if log_file:
        with open(log_file, "w", encoding="utf-8") as f:
            proc = subprocess.run(
                cmd, cwd=cwd, env=env, stdout=f, stderr=subprocess.STDOUT, check=False
            )
    else:
        proc = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, check=False)

    if proc.returncode != 0:
        err_msg = f"Comando falhou (exit={proc.returncode}): {' '.join(cmd)}"
        if log_file and log_file.exists():
            err_msg += f"\nÚltimas linhas de {log_file}:\n" + "\n".join(
                log_file.read_text(encoding="utf-8", errors="ignore").splitlines()[-15:]
            )
        elif not log_file and proc.stderr:
            err_msg += f"\nSTDERR:\n{proc.stderr[-1000:]}"
        raise RuntimeError(err_msg)


def load_selected_cases(csv_path: Path, selected_ids: list[str]) -> list[dict]:
    """Lê o CSV experimental e retorna as linhas correspondentes aos IDs escolhidos."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Base de dados não encontrada: {csv_path}")

    rows_by_id: dict[str, dict] = {}
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, delimiter=";")
        for row in reader:
            gl_id = str(row.get("GLDataID", "")).strip()
            if gl_id in selected_ids and gl_id not in rows_by_id:
                rows_by_id[gl_id] = row

    missing = [gid for gid in selected_ids if gid not in rows_by_id]
    if missing:
        raise ValueError(f"IDs não encontrados no CSV: {missing}")

    return [rows_by_id[gid] for gid in selected_ids]


def build_config_from_row(row: dict, end_time: float, num_cores: int) -> SimulationConfig:
    """Constrói uma SimulationConfig completa a partir de uma linha da base experimental."""
    incli = float(row["PipeIncliGL"])
    if abs(incli) > 1e-9:
        raise ValueError(f"Caso {row['GLDataID']} possui inclinação ({incli} deg) != 0.")

    dp_exp = float(row["PressureDropGL"])
    if dp_exp <= 0:
        raise ValueError(f"Caso {row['GLDataID']} possui PressureDropGL inválido ({dp_exp}).")

    holdup_exp = float(row["Liq1HoldUPMeasuredGL"])
    if not (0.0 < holdup_exp < 1.0):
        raise ValueError(f"Caso {row['GLDataID']} possui holdup inválido ({holdup_exp}).")

    pipe_dia = float(row["PipeDiaGL"])
    u_sg = float(row["GasSuperficialVelGL"])
    u_sl = float(row["Liq1SuperficialVelGL"])
    rho_g = float(row["GasDensityGL"])
    mu_g = float(row["GasViscosityGL"])
    rho_l = float(row["Liq1DensityGL"])
    mu_l = float(row["Liq1ViscosityGL"])

    sigma_str = row.get("Liq1SurTensionGL") or row.get("GasLiqSurTensionGL")
    sigma_val = float(sigma_str)

    # Atualiza todos os campos derivados explicitamente para evitar valores padrão antigos
    return SimulationConfig().model_copy(
        update={
            "diameter": pipe_dia,
            "length": 2.0,
            "roughness": 0.0,
            "inlet_alpha_oil": holdup_exp,
            "inlet_alpha_gas": 1.0 - holdup_exp,
            "velocity_oil": u_sl / holdup_exp,
            "velocity_gas": u_sg / (1.0 - holdup_exp),
            "velocity_inlet": u_sl + u_sg,
            "oil": FluidProps(rho=rho_l, nu=mu_l / rho_l),
            "gas": FluidProps(rho=rho_g, nu=mu_g / rho_g),
            "sigma": sigma_val,
            "mesh_factor": 1.0,
            "end_time": end_time,
            "num_cores": num_cores,
        }
    )


def append_result_row(output_csv: Path, result: dict, write_header: bool) -> None:
    """Salva uma linha de resultado incrementalmente no CSV de saída."""
    mode = "w" if write_header else "a"
    with open(output_csv, mode, encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES, delimiter=";")
        if write_header:
            writer.writeheader()
        writer.writerow(result)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Roda múltiplos casos experimentais horizontais do CSV e gera CSV de validação."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=DEFAULT_CSV_PATH,
        help="Caminho para o CSV da base de dados experimental.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_CSV,
        help="Caminho para o CSV de resultados gerado.",
    )
    parser.add_argument(
        "--ids",
        nargs="+",
        default=DEFAULT_SELECTED_IDS,
        help="Lista de GLDataIDs a simular.",
    )
    parser.add_argument(
        "--end-time",
        type=float,
        default=3.0,
        help="Tempo físico de simulação (s) para cada caso (padrão: 10.0).",
    )
    parser.add_argument(
        "--cores",
        type=int,
        default=10,
        help="Número de núcleos MPI (padrão: 10).",
    )
    parser.add_argument(
        "--reuse",
        action="store_true",
        help="Reaproveita simulações já reconstruídas em runs/val_<ID> (pula para o pós-processamento).",
    )
    args = parser.parse_args()

    env = get_openfoam_env()
    cases = load_selected_cases(args.csv, args.ids)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print(f"VALIDAÇÃO MULTI-CASO ({len(cases)} casos horizontais)")
    print(f"Base experimental : {args.csv}")
    print(f"Saída             : {args.output}")
    print(f"EndTime / Cores   : {args.end_time} s / {args.cores} cores")
    print("=" * 72)

    for idx, row in enumerate(cases):
        gl_id = str(row["GLDataID"]).strip()
        flow_regime = str(row["FlowRegimeGL"]).strip()
        u_sg = float(row["GasSuperficialVelGL"])
        u_sl = float(row["Liq1SuperficialVelGL"])
        rho_g = float(row["GasDensityGL"])
        mu_g = float(row["GasViscosityGL"])
        rho_l = float(row["Liq1DensityGL"])
        mu_l = float(row["Liq1ViscosityGL"])
        sigma_val = float(row.get("Liq1SurTensionGL") or row.get("GasLiqSurTensionGL"))
        pressure_pa = float(row["SystPressureGL"]) if float(row["SystPressureGL"]) > 0 else 101325.0
        dp_exp = float(row["PressureDropGL"])
        holdup_exp = float(row["Liq1HoldUPMeasuredGL"])
        pipe_dia = float(row["PipeDiaGL"])

        print(f"\n[{idx + 1}/{len(cases)}] Caso GLDataID={gl_id} (Regime={flow_regime})")
        print(
            f"  U_sg={u_sg:.4f} m/s | U_sl={u_sl:.4f} m/s | "
            f"Holdup_Exp={holdup_exp:.3f} | GradP_Exp={dp_exp:.2f} Pa/m"
        )

        result_row = {
            "GLDataID": gl_id,
            "FlowRegimeGL": flow_regime,
            "PipeDia_m": f"{pipe_dia:.4f}",
            "U_sg_m_s": f"{u_sg:.6f}",
            "U_sl_m_s": f"{u_sl:.6f}",
            "Rho_G_kg_m3": f"{rho_g:.4f}",
            "Mu_G_Pa_s": f"{mu_g:.6e}",
            "Rho_L_kg_m3": f"{rho_l:.4f}",
            "Mu_L_Pa_s": f"{mu_l:.6e}",
            "Sigma_N_m": f"{sigma_val:.6f}",
            "Pressure_Pa": f"{pressure_pa:.2f}",
            "Cells": "",
            "EndTime_s": f"{args.end_time:.1f}",
            "Grad_P_Exp_Pa_m": f"{dp_exp:.4f}",
            "Grad_P_CFD_Pa_m": "",
            "Erro_Grad_P_CFD_pct": "",
            "Grad_P_LM_Pa_m": "",
            "Erro_Grad_P_LM_pct": "",
            "Holdup_Exp": f"{holdup_exp:.4f}",
            "Holdup_CFD": "",
            "Erro_Holdup_CFD_pct": "",
            "Holdup_LM": "",
            "yPlus_Min": "",
            "yPlus_Max": "",
            "yPlus_Avg": "",
            "WallTime_s": "",
            "Status": "FAILED",
        }

        t_start = time.time()
        try:
            cfg = build_config_from_row(row, end_time=args.end_time, num_cores=args.cores)
            case_dir = RUNS_DIR / f"val_{gl_id}"
            reconstruct_log = case_dir / "log.reconstructPar"
            already_finished = (
                args.reuse
                and reconstruct_log.exists()
                and "\nEnd" in reconstruct_log.read_text(encoding="utf-8", errors="ignore")[-200:]
            )

            if already_finished:
                print("  - Reaproveitando simulação concluída (--reuse)", flush=True)
                with contextlib.redirect_stdout(io.StringIO()):
                    cells = get_mesh_cells(case_dir)
                result_row["Cells"] = str(cells)
            else:
                if case_dir.exists():
                    shutil.rmtree(case_dir)
                (case_dir / "0").mkdir(parents=True, exist_ok=True)
                (case_dir / "constant").mkdir(parents=True, exist_ok=True)
                (case_dir / "system").mkdir(parents=True, exist_ok=True)

                # 1. Geração de malha e dicionários OpenFOAM (silencioso no terminal)
                print("  - Setup do caso (malha/system/constant/0)", flush=True)
                with contextlib.redirect_stdout(io.StringIO()):
                    gm.generate_blockmesh_dict(
                        cfg, case_dir / "system" / "blockMeshDict", wall_expansion_ratio=8.0
                    )
                    setup_system_files(cfg, case_dir)
                    setup_constant_files(cfg, case_dir, model_name="kOmegaSST")
                    setup_zero_files(cfg, case_dir)

                # 2. Execução OpenFOAM
                run_cmd(
                    ["blockMesh"],
                    cwd=case_dir,
                    env=env,
                    log_file=case_dir / "log.blockMesh",
                    label="blockMesh",
                )
                with contextlib.redirect_stdout(io.StringIO()):
                    cells = get_mesh_cells(case_dir)
                result_row["Cells"] = str(cells)
                run_cmd(
                    ["decomposePar"],
                    cwd=case_dir,
                    env=env,
                    log_file=case_dir / "log.decomposePar",
                    label="decomposePar",
                )
                run_cmd(
                    ["mpirun", "-np", str(args.cores), "interFoam", "-parallel"],
                    cwd=case_dir,
                    env=env,
                    log_file=case_dir / "log.interFoam",
                    label=f"interFoam (-np {args.cores})",
                )
                run_cmd(
                    ["reconstructPar"],
                    cwd=case_dir,
                    env=env,
                    log_file=case_dir / "log.reconstructPar",
                    label="reconstructPar",
                )

            # 3. Pós-processamento CFD (silencioso no terminal)
            print("  - Pós-processamento", flush=True)
            z_start = cfg.length * (SAMPLING_START_PCT / 100.0)
            z_end = cfg.length * (SAMPLING_END_PCT / 100.0)
            with contextlib.redirect_stdout(io.StringIO()):
                cfd_metrics = extract_cfd_gradient_and_holdup(
                    case_dir, z_start, z_end, args.cores
                )
                yp_metrics = extract_yplus(case_dir, args.cores)

            dp_cfd = cfd_metrics.get("grad_p_CFD_Pa_m")
            holdup_cfd = cfd_metrics.get("holdup_CFD_avg")
            if dp_cfd is None or holdup_cfd is None:
                raise RuntimeError("Falha ao extrair gradiente de pressão ou holdup do CFD.")

            # 4. Modelo analítico Lockhart-Martinelli (Chisholm)
            area = math.pi * (pipe_dia / 2.0) ** 2
            lm_model = ModeloFasesSeparadasChisholm(
                Q_L=u_sl * area,
                Q_G=u_sg * area,
                D=pipe_dia,
                theta_deg=0.0,
                rho_L=rho_l,
                rho_G=rho_g,
                mu_L=mu_l,
                mu_G=mu_g,
                p_Pa=pressure_pa,
            )
            dp_lm = lm_model.dp_dz_total_incomp
            holdup_lm = lm_model.y_L

            err_dp_cfd = ((dp_cfd - dp_exp) / dp_exp) * 100.0
            err_dp_lm = ((dp_lm - dp_exp) / dp_exp) * 100.0
            err_h_cfd = ((holdup_cfd - holdup_exp) / holdup_exp) * 100.0

            wall_time = time.time() - t_start
            result_row.update(
                {
                    "Cells": str(cells),
                    "Grad_P_CFD_Pa_m": f"{dp_cfd:.4f}",
                    "Erro_Grad_P_CFD_pct": f"{err_dp_cfd:.2f}",
                    "Grad_P_LM_Pa_m": f"{dp_lm:.4f}",
                    "Erro_Grad_P_LM_pct": f"{err_dp_lm:.2f}",
                    "Holdup_CFD": f"{holdup_cfd:.4f}",
                    "Erro_Holdup_CFD_pct": f"{err_h_cfd:.2f}",
                    "Holdup_LM": f"{holdup_lm:.4f}",
                    "yPlus_Min": (
                        f"{yp_metrics['min']:.2f}" if yp_metrics.get("min") is not None else ""
                    ),
                    "yPlus_Max": (
                        f"{yp_metrics['max']:.2f}" if yp_metrics.get("max") is not None else ""
                    ),
                    "yPlus_Avg": (
                        f"{yp_metrics['avg']:.2f}" if yp_metrics.get("avg") is not None else ""
                    ),
                    "WallTime_s": f"{wall_time:.1f}",
                    "Status": "OK",
                }
            )
            print(
                f"  -> OK ({wall_time:.1f}s) | GradP_CFD={dp_cfd:.2f} Pa/m "
                f"({err_dp_cfd:+.1f}%) | Holdup_CFD={holdup_cfd:.4f} ({err_h_cfd:+.1f}%)"
            )
        except Exception as exc:
            wall_time = time.time() - t_start
            result_row["WallTime_s"] = f"{wall_time:.1f}"
            print(f"  -> ERRO no caso {gl_id}: {exc}")

        append_result_row(args.output, result_row, write_header=(idx == 0))

    print("\n" + "=" * 72)
    print(f"Validação concluída. Resultados salvos em: {args.output}")
    print("=" * 72)


if __name__ == "__main__":
    main()
