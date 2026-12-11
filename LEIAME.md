# Códigos do artigo: ablação e sensibilidade do filtro Rényi-Gama em grafo

## Instalação (VS Code, terminal integrado)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    |  Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
```

Abra a pasta no VS Code, selecione o interpretador da `.venv` (Ctrl+Shift+P → "Python: Select Interpreter")
e rode os comandos abaixo no terminal integrado, **dentro desta pasta**.

## Arquivos

| Arquivo | O que faz |
|---|---|
| `despeckle.py` | Biblioteca: similaridades (euclidiana na intensidade, euclidiana no log, Rényi-Gama), NLM iterativo, grafo (𝓛 = G − W), solver Newton-CG (termo Gama) e variante com termo gaussiano no log, baselines (Lee, NLM-log, BM3D-log, PPB) e métricas |
| `testimages.py` | Phantom sintético e imagens padrão (Cameraman, Astronaut, Moon, Grass — sem Lena) |
| `run_synthetic.py` | Experimento com speckle simulado: baselines + ablação A–G e F1, L = 1, 4, 16, 3 realizações |
| `run_sensitivity.py` | Sensibilidade (λ0, h_g, α, h0 do piloto, patch, busca, normalização, erro em L), varredura justa de h por variante, speckle correlacionado, convergência e tempo |
| `run_real_ablation.py` | **Ablação nas cenas reais de Furnas** (precisa do acesso ao INPE) |
| `figura_ablacao_real.py` | Figura da ablação real (dB e imagens-razão) |
| `fig_static.py` | Figuras das imagens limpas e da Proposição 1 |
| `sar_gd_nlm.py`, `sar_graph.py`, `sentinel1_inpe.py`, `mapa_agua.py`, `figura_*.py` | Códigos do artigo do SBSR (inalterados, usados pelo script real) |

## 1. Ablação nas cenas reais (o que falta para fechar a Tabela do artigo)

Use os recortes que você já gerou no SBSR (`recorte_<ID>_vv.npz`, saída do `sentinel1_inpe.py preparar`):

```bash
python run_real_ablation.py --recorte recorte_S1A_IW_GRDH_1SDV_20250817T083837_20250817T083906_060573_0788B9_26D9_vv.npz
python run_real_ablation.py --recorte recorte_S1A_IW_GRDH_1SDV_20250419T083841_20250419T083910_058823_074A0C_E27D_vv.npz
```

- Busca o Sentinel-2 no INPE e calcula F1, kappa e acurácia na margem. Sem internet ou para testar rápido, use `--sem-agua` (só ENL e imagem-razão). Se já tiver as bandas, use `--s2-arquivos B03.tif B08.tif SCL.tif`.
- Saídas: `<recorte>_sub2_ablation.csv` (tabela) e `<recorte>_sub2_ablation.npz` (todas as imagens filtradas).
- Demora alguns minutos por cena (o PPB e as variantes em grafo são os mais lentos).

Depois:

```bash
python figura_ablacao_real.py --base recorte_<ID>_vv_sub2_ablation
```

**Me mande os dois `.csv` (e, se puder, as figuras)** que eu preencho as células marcadas como pendentes no artigo.

## 2. Reproduzir os experimentos sintéticos (opcional; já rodei aqui)

```bash
python run_synthetic.py --out ../results/synth.csv          # ~3 h em 1 núcleo
python run_sensitivity.py --part sens
python run_sensitivity.py --part fair
python run_sensitivity.py --part corr
python run_sensitivity.py --part conv
python fig_static.py
```

Para paralelizar, rode `run_synthetic.py` em dois terminais com `--images` diferentes e saídas diferentes.

## Notação (igual ao artigo)

- `L` = número de looks, sempre.
- Laplaciano do grafo: 𝓛 = G − W, com G = diag(W1) (grau). Não usamos D para o grau porque D_α é a divergência.
- Energia: E(u) = L Σ(u_i + y_i e^(−u_i)) + (λ/2) uᵀ𝓛u, com λ = λ0 · L / grau médio.
  Gradiente L(1 − y⊙e^(−u)) + λ𝓛u; Hessiana L diag(y⊙e^(−u)) + λ𝓛.
  (O texto do SBSR escrevia λuᵀ𝓛u com gradiente 2λ𝓛u; o código sempre usou (λ/2). Agora texto e código coincidem.)

## Novo: resolução original (sem a média 2x2) e referência Sentinel-2 salva

O `run_real_ablation.py` agora aceita `--subamostrar 1` (resolução original, 10 m) e grava a
referência do Sentinel-2 alinhada em `<recorte>_sub<N>_referencia_s2.npz`, para que os mapas de
água possam ser recalculados sem acesso ao INPE.

```bash
python run_real_ablation.py --recorte <recorte agosto>_vv.npz --subamostrar 1
python run_real_ablation.py --recorte <recorte abril>_vv.npz  --subamostrar 1
python run_real_ablation.py --recorte <recorte agosto>_vv.npz        # de novo com 2x2, só para gravar a referência
python run_real_ablation.py --recorte <recorte abril>_vv.npz
```
Na resolução original cada cena leva alguns minutos a mais (512 x 512).
