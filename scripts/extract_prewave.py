"""
Extrai a série temporal completa (0.05 s .. 3.0 s) dos 5 casos já simulados
em `runs/val_<GLDataID>` e compara a janela pré-onda (parametrizada pelo
tempo adimensional de trânsito do gás, t* = t * U_g / L) com o regime final.

Não roda o interFoam novamente: apenas executa `postProcess` sobre os tempos
já gravados no disco.

Saídas:
  - results_timeseries.csv          (série completa dP(t) e Holdup(t) dos 5 casos)
  - results_prewave_comparison.csv  (comparação Pré-Onda vs Final vs LM vs Exp)
"""

import argparse
import csv
import math
import shutil
import statistics
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.post_process import (
    SAMPLING_END_PCT,
    SAMPLING_START_PCT,
    create_plane_dict,
    run_foam_cmd,
)

PIPE_LENGTH_M = 2.0
MULTICASE_CSV = PROJECT_ROOT / "results_multicase.csv"
RUNS_DIR = PROJECT_ROOT / "runs"
OUT_TIMESERIES = PROJECT_ROOT / "results_timeseries.csv"
OUT_COMPARISON = PROJECT_ROOT / "results_prewave_comparison.csv"


def parse_surface_series(case_dir: Path, dict_name: str) -> dict[float, float]:
    """Lê todos os instantes gravados em postProcessing/<dict_name>/**/*.dat."""
    post_dir = case_dir / "postProcessing" / dict_name
    series: dict[float, float] = {}
    if not post_dir.exists():
        return series

    for dat_file in post_dir.glob("**/*.dat"):
        for line in dat_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            try:
                t_val = float(parts[0])
                val = float(parts[-1])
            except ValueError:
                continue
            if t_val > 0.0 and math.isfinite(val):
                series[round(t_val, 4)] = val
    return series


def extract_full_series(case_dir: Path, num_cores: int) -> list[tuple[float, float, float]]:
    """Executa postProcess em todos os tempos gravados e retorna [(t, dP, holdup)]."""
    z_start = PIPE_LENGTH_M * (SAMPLING_START_PCT / 100.0)
    z_end = PIPE_LENGTH_M * (SAMPLING_END_PCT / 100.0)
    l_sample = abs(z_end - z_start)

    tasks = [
        ("plane_p_start_all", z_start, "p_rgh"),
        ("plane_p_end_all", z_end, "p_rgh"),
        ("plane_alpha_start_all", z_start, "alpha.oil"),
        ("plane_alpha_end_all", z_end, "alpha.oil"),
    ]
    data: dict[str, dict[float, float]] = {}

    for dict_name, z_pos, field_name in tasks:
        old_post = case_dir / "postProcessing" / dict_name
        if old_post.exists():
            shutil.rmtree(old_post, ignore_errors=True)
        create_plane_dict(case_dir, dict_name, z_pos, field_name)
        res = run_foam_cmd(case_dir, f"postProcess -case {case_dir} -func {dict_name}", num_cores)
        if res.returncode != 0:
            raise RuntimeError(f"postProcess falhou em {case_dir.name}/{dict_name}: {res.stderr.strip()}")
        data[dict_name] = parse_surface_series(case_dir, dict_name)

    common_times = sorted(
        set(data["plane_p_start_all"])
        & set(data["plane_p_end_all"])
        & set(data["plane_alpha_start_all"])
        & set(data["plane_alpha_end_all"])
    )

    rows: list[tuple[float, float, float]] = []
    for t in common_times:
        p1 = data["plane_p_start_all"][t]
        p2 = data["plane_p_end_all"][t]
        a1 = data["plane_alpha_start_all"][t]
        a2 = data["plane_alpha_end_all"][t]
        dp_dz = (p1 - p2) / l_sample
        holdup = 0.5 * (a1 + a2)
        rows.append((t, dp_dz, holdup))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extrai série temporal e janela pré-onda parametrizada por t*."
    )
    parser.add_argument("--cores", type=int, default=10, help="Núcleos para postProcess paralelo.")
    parser.add_argument("--tstar-min", type=float, default=1.0, help="t* mínimo da janela pré-onda (padrão: 1.0).")
    parser.add_argument("--tstar-max", type=float, default=2.0, help="t* máximo da janela pré-onda (padrão: 2.0).")
    args = parser.parse_args()

    if not MULTICASE_CSV.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {MULTICASE_CSV}")

    with open(MULTICASE_CSV, "r", encoding="utf-8-sig", newline="") as f:
        cases = list(csv.DictReader(f, delimiter=";"))

    ts_rows: list[dict] = []
    comp_rows: list[dict] = []

    print(f"Extraindo série temporal (t* = [{args.tstar_min}, {args.tstar_max}])...")
    for row in cases:
        gl_id = row["GLDataID"].strip()
        case_dir = RUNS_DIR / f"val_{gl_id}"
        if not case_dir.exists():
            print(f"  [SKIP] {case_dir} não encontrado.")
            continue

        u_sg = float(row["U_sg_m_s"])
        holdup_exp = float(row["Holdup_Exp"])
        u_gas = u_sg / (1.0 - holdup_exp)
        t_transit = PIPE_LENGTH_M / u_gas

        print(f"  -> Caso {gl_id} (U_g={u_gas:.2f} m/s, 1 trânsito L/U_g={t_transit:.3f} s)...", flush=True)
        series = extract_full_series(case_dir, args.cores)
        if not series:
            print(f"     [AVISO] Nenhum tempo extraído para {gl_id}.")
            continue

        for t, dp_dz, holdup in series:
            t_star = t / t_transit
            ts_rows.append(
                {
                    "GLDataID": gl_id,
                    "t_s": f"{t:.4f}",
                    "t_star": f"{t_star:.3f}",
                    "Grad_P_CFD_Pa_m": f"{dp_dz:.4f}",
                    "Holdup_CFD": f"{holdup:.4f}",
                }
            )

        # Seleciona a janela pré-onda parametrizada por t* = t / (L / U_g)
        pre_window = [item for item in series if args.tstar_min <= (item[0] / t_transit) <= args.tstar_max]
        if not pre_window:
            # Fallback caso nenhum tempo caia exatamente no intervalo
            pre_window = [item for item in series if item[0] >= t_transit][:5]

        dp_pre = statistics.median(item[1] for item in pre_window)
        hl_pre = statistics.median(item[2] for item in pre_window)
        t_pre_ini = pre_window[0][0]
        t_pre_fim = pre_window[-1][0]

        dp_exp = float(row["Grad_P_Exp_Pa_m"])
        dp_lm = float(row["Grad_P_LM_Pa_m"])
        dp_final = float(row["Grad_P_CFD_Pa_m"])
        hl_final = float(row["Holdup_CFD"])

        comp_rows.append(
            {
                "GLDataID": gl_id,
                "U_g_m_s": f"{u_gas:.2f}",
                "t_transit_s": f"{t_transit:.3f}",
                "Janela_PreOnda_s": f"{t_pre_ini:.2f}-{t_pre_fim:.2f}",
                "Grad_P_Exp_Pa_m": f"{dp_exp:.2f}",
                "Grad_P_LM_Pa_m": f"{dp_lm:.2f}",
                "Grad_P_PreOnda_Pa_m": f"{dp_pre:.2f}",
                "Grad_P_Final_Pa_m": f"{dp_final:.2f}",
                "Razao_Pre_vs_LM": f"{dp_pre / dp_lm:.2f}",
                "Razao_Final_vs_LM": f"{dp_final / dp_lm:.2f}",
                "Holdup_Exp": f"{holdup_exp:.4f}",
                "Holdup_PreOnda": f"{hl_pre:.4f}",
                "Holdup_Final": f"{hl_final:.4f}",
            }
        )
        print(
            f"     Pré-onda ({t_pre_ini:.2f}–{t_pre_fim:.2f}s): dP={dp_pre:.2f} Pa/m "
            f"(LM={dp_lm:.2f}, Final={dp_final:.2f}) | H_L={hl_pre:.4f}"
        )

    if ts_rows:
        with open(OUT_TIMESERIES, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(ts_rows[0].keys()), delimiter=";")
            writer.writeheader()
            writer.writerows(ts_rows)
        print(f"\nSérie temporal salva em: {OUT_TIMESERIES}")

    if comp_rows:
        with open(OUT_COMPARISON, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(comp_rows[0].keys()), delimiter=";")
            writer.writeheader()
            writer.writerows(comp_rows)
        print(f"Comparação pré-onda salva em: {OUT_COMPARISON}")


if __name__ == "__main__":
    main()
