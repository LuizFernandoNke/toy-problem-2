# Toy Problem 2: Escoamento Bifásico Estratificado Óleo–Gás e Instabilidade de Kelvin-Helmholtz (`interFoam`)

Simulação numérica via **OpenFOAM v2606 (`interFoam` / VOF)** e automação em Python (Pydantic) para estudo do escoamento bifásico estratificado óleo–gás, evolução da instabilidade interfacial de **Kelvin-Helmholtz (KH)** e validação frente aos dados experimentais de **Mukherjee (1979) — Base de Tulsa (`GLDataID = 26894`)**.

---

## Caso Físico e Parâmetros de Referência

* **Geometria:** tubo horizontal de diâmetro interno $D = 0{,}0381\text{ m}$ e comprimento $L = 2{,}0\text{ m}$.
* **Fases:**
  * **Óleo (fundo):** $\alpha_L = 0{,}08$, $U_{sl} = 0{,}039624\text{ m/s}$ ($U_L = 0{,}4953\text{ m/s}$), $\rho_L = 801{,}78\text{ kg/m}^3$, $\nu_L = 1{,}696 \times 10^{-6}\text{ m}^2/\text{s}$ ($Re_L \approx 890$, laminar).
  * **Gás (topo):** $\alpha_G = 0{,}92$, $U_{sg} = 3{,}483864\text{ m/s}$ ($U_G = 3{,}7868\text{ m/s}$), $\rho_G = 2{,}376\text{ kg/m}^3$, $\nu_G = 4{,}207 \times 10^{-6}\text{ m}^2/\text{s}$ ($Re_G \approx 31.552$, turbulento).
  * **Tensão superficial:** $\sigma = 0{,}024298\text{ N/m}$.
* **Referências de validação (`z = 1,1 m` a `1,7 m`):**
  * **Experimental (`Mukherjee, 1979`):** $\Delta P_{\text{exp}} = 14{,}83\text{ Pa/m}$ | Holdup $= 0{,}08$
  * **Analítico (`Lockhart–Martinelli / Chisholm, 1967`):** $\Delta P_{\text{LM}} = 49{,}34\text{ Pa/m}$ | Holdup $= 0{,}13$ ($X = 0{,}3638$, $C = 12$)

---

## Arquitetura do Projeto

* `config/simulation_config.py`: configuração central parametrizada via **Pydantic**.
* `scripts/generate_mesh.py`: geração de malha cilíndrica O-grid (`blockMesh`) com refino na parede (`wall_expansion_ratio = 8.0`, 90.000 células na malha base).
* `scripts/setup_0.py`: inicialização e condição de entrada pré-desenvolvida via `codedFixedValue` / `#codeStream`:
  * **Óleo:** perfil parabólico laminar (Hagen–Poiseuille) abaixo de $y_{\text{base}} = -0{,}01394\text{ m}$;
  * **Gás:** perfil turbulento lei de potência $1/7$ (Prandtl–Nikuradse) acima de $y_{\text{base}}$;
  * **Interface:** transição suave via tangente hiperbólica ($\tanh$) com espessura $\delta = 0{,}5\text{ mm}$;
  * **Parede:** regime hidraulicamente liso ($K_s^+ \approx 1{,}4 < 5$), utilizando `nutUSpaldingWallFunction` + `omegaWallFunction`.
* `scripts/setup_system.py`: gera `fvSchemes`, `fvSolution`, `controlDict` (com monitoramento de `yPlus` no log sem gravar campos extras) e `fvOptions` com:
  * **`multiphaseStabilizedTurbulence`** (Larsen & Fuhrman, 2018 — $\alpha = 1{,}36$, $\lambda_2 = 0{,}05$) para mitigar a superprodução de turbulência na interface;
  * **`limitTurbulenceViscosity`** (`c = 35`) para limitar o excesso de $\nu_t$ no núcleo do gás.
* `scripts/run_grid_independence.py`: estudo de independência de malha em 3 níveis pela metodologia **ASME GCI (Celik et al., 2008)**, exportando `result_GI.csv`.
* `scripts/run_alpha_sensitivity.py`: bateria automatizada de sensibilidade ao parâmetro $\alpha$ em $t = 3{,}0\text{ s}$, exportando `results_alpha_sensitivity.csv`.
* `scripts/post_process.py`: extração de gradiente de pressão, holdup, $y^+$ e comparação experimental/Lockhart–Martinelli para `results.csv`.

---

## Principais Resultados

### 1. Independência de Malha — ASME GCI (`result_GI.csv`, $t = 1{,}5\text{ s}$)

| Malha | `mesh_factor` | Células | $y^+$ Médio | `Grad_P_CFD` (Pa/m) | `Holdup_CFD` | Erro Rel. | **GCI** | Tempo |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Grossa** | `0.707` | 40.320 | 7,38 | 81,45 | 0,0820 | — | — | ~30 min |
| **Média** | `1.000` | 90.000 | 5,97 | **75,07** | 0,0749 | 8,51% | 5,55% | ~1h13m |
| **Fina** | `1.414` | 248.724 | 4,43 | **73,71** | 0,0796 | **1,83%** | **0,80%** | ~4h56m |

* **Convergência monotônica**, valor extrapolado de Richardson $= 73{,}24\text{ Pa/m}$ e **`GCI_fina = 0,80%`** ($\ll 5\%$), validando a **Malha Média (`90.000` células)** com economia de ~4× no tempo computacional.

### 2. Sensibilidade ao Amortecimento Interfacial $\alpha$ (`results_alpha_sensitivity.csv`, $t = 3{,}0\text{ s}$, `c = 35`)

| `Alpha_MST` | `Grad_P_CFD` (Pa/m) | `Holdup_CFD` | Erro Holdup | $y^+$ Médio | Tempo | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **0.05** | 188,44 | 0,1007 | 25,9% | 6,51 | ~3h00 | `OK` |
| **1.36** *(padrão literatura)* | **152,38** | 0,1019 | 27,4% | 6,14 | ~2h40 | `OK` |
| **2.50** | **143,99** | **0,0966** | **20,7%** | 5,88 | ~2h08 | `OK` |
| **4.00** | — | — | — | — | ~34 min | `ERRO (exit 136)` |

### 3. Síntese Técnica
* O `kOmegaSST` mostrou-se numericamente estável em todas as rodadas completas, enquanto modelos da família $k\text{-}\varepsilon$ (`kEpsilon` e `realizableKE`) apresentaram *Floating point exception* na passagem das ondas interfaciais (alinhado à maior taxa de instabilidade demonstrada por Larsen & Fuhrman, 2018).
* O **holdup** e a evolução das **ondas de Kelvin-Helmholtz** foram bem reproduzidos (`0,075` em regime inicial liso a `0,097–0,105` em `3 s`, frente a `0,08` experimental).
* Para o gradiente de pressão ($\Delta P$), enquanto a interface permanece lisa ($t \le 1\text{ s}$) obtém-se `39–45 Pa/m`; após o desenvolvimento das ondas ($t > 1{,}5\text{ s}$), a formulação VOF de fluido único (`interFoam` + RANS) com razão de densidade `337×` satura em torno de `~144–152 Pa/m`.

---

## Como Executar

1. **Criar e ativar o ambiente virtual:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Rodar a pipeline principal:**
   ```bash
   python3 run_pipeline.py
   ```

3. **Rodar o estudo de independência de malha (ASME GCI):**
   ```bash
   python3 scripts/run_grid_independence.py
   ```

4. **Rodar a bateria de sensibilidade de `alpha`:**
   ```bash
   python3 scripts/run_alpha_sensitivity.py
   ```
