# IPCA — Projeto 02 (Inteligência Artificial)
## Métodos de Machine Learning (Classificação | Clustering | Regras de Associação)

**Curso:** Licenciatura em Engenharia de Sistemas Informáticos  
**Unidade Curricular:** Inteligência Artificial  
**Ano letivo:** 2025/2026  
**Grupo:** G08  

**Elementos do grupo**
- Fernando Salgueiro (nº 39)  
- Marco Alves (nº 23036)  
- Hélder Costa (nº 29576)  
- Hugo Lopes (nº 30516)  
- Cláudio Fernandes (nº 30517)  

---

## 0. Enquadramento

O projeto aplica, compara e justifica abordagens de *Machine Learning* em três vertentes, no domínio de **análise de jogadores de futebol** (FIFA 22), com foco no apoio a processos de triagem e *scouting*:

1) **Aprendizagem supervisionada (Classificação)** — previsão da posição geral do jogador (GK/DEF/MID/FWD).  
2) **Aprendizagem não supervisionada (Clustering)** — identificação de perfis de jogadores para *scouting* sem rótulos.  
3) **Regras de associação (Apriori)** — descoberta de padrões frequentes e associações entre atributos e perfis.

---

## 1. Repositório

O projeto encontra-se disponível no repositório privado, conforme as instruções de submissão.

```
https://github.com/claudionandes/IA25_P02_G08_TP2
```

---

## 2. Estrutura do projeto

Estrutura recomendada (mantida na entrega):

```text
/IA25_P02_G08
  |-- data/
  |     |-- players_22.csv
  |-- notebooks/
  |     |-- 1_Classificacao.ipynb
  |     |-- 2_Clustering.ipynb
  |     |-- 3_Regras_Associacao.ipynb
  |
  |-- requirements.txt
  |-- README.md
```

> Nota: Os notebooks foram preparados para execução integral (“Run All”).  
> Importante: alguns caminhos são relativos ao diretório `notebooks/` (ver Secção 5.3).

---

## 3. Dataset utilizado

**Nome:** FIFA 22 Complete Player Dataset  
**Fonte:** Kaggle  
**Ficheiro esperado na entrega:** `data/players_22.csv`

```text
https://www.kaggle.com/datasets/stefanoleone992/fifa-22-complete-player-dataset
```

---

## 4. Requisitos técnicos e ambiente

Requisitos recomendados:
- Python **3.10+**
- Jupyter Notebook ou JupyterLab

Bibliotecas principais (ver `requirements.txt`):
- `pandas`, `numpy` — processamento e manipulação de dados  
- `scikit-learn` — modelos, validação, pipelines, métricas  
- `matplotlib`, `seaborn` — visualização  
- `mlxtend` — Apriori (regras de associação)

---

## 5. Instalação e execução

### 5.1 Criar ambiente virtual (recomendado)

Windows (PowerShell):
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Linux/macOS:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 5.2 Instalar dependências

```bash
pip install -r requirements.txt
```

### 5.3 Garantir dataset no local esperado

O dataset deve existir em:

```text
data/players_22.csv
```

> Os notebooks carregam o dataset com um caminho relativo a partir da pasta `notebooks/` (ex.: `../data/players_22.csv`).  
> Recomenda-se abrir o Jupyter na raiz do projeto e executar os notebooks normalmente (ou, alternativamente, confirmar que a pasta de trabalho do notebook é `notebooks/`).

### 5.4 Executar Jupyter

```bash
jupyter notebook
# ou
jupyter lab
```

---

## 6. Notebook 1 — Classificação (Aprendizagem Supervisionada)

**Ficheiro:** `notebooks/1_Classificacao.ipynb`

### 6.1 Objetivo

Classificar automaticamente a **posição geral** do jogador em 4 classes:
- **GK** (Guarda-redes)
- **DEF** (Defesa)
- **MID** (Médio)
- **FWD** (Avançado)

com base em atributos técnicos/físicos/mentais do dataset.

### 6.2 Metodologia (pipeline implementado)

1) **Definição do alvo (Target Engineering)**  
   - Construção do target “General_Position” a partir das posições do jogador.

2) **Preparação e limpeza**  
   - seleção de *features* relevantes  
   - tratamento de valores em falta via `SimpleImputer(strategy='median')`  
   - normalização com `StandardScaler` dentro de `Pipeline` (reduz risco de *data leakage*)

3) **Benchmarking (comparação de algoritmos)**  
   - Decision Tree  
   - SVM  
   - Random Forest  
   - utilização de `class_weight='balanced'` para mitigar desequilíbrios de classes  
   - validação cruzada (cv=5) com **Accuracy** como métrica comparativa principal

4) **Otimização (Fine-Tuning)**  
   - `GridSearchCV` sobre Random Forest (cv=5; `scoring='accuracy'`)  
   - grelha de hiperparâmetros: `n_estimators`, `max_depth`, `min_samples_split`

5) **Avaliação final e interpretação**  
   - métricas: Accuracy e **Macro-F1** (indicador robusto para classes desbalanceadas)  
   - matriz de confusão e relatório por classe  
   - interpretabilidade via `feature_importances_` (importância global das variáveis)

6) **Prova de conceito (Real-World Testing)**  
   - validação qualitativa com exemplos de jogadores reais (ex.: L. Messi, Cristiano Ronaldo, K. De Bruyne, V. van Dijk)

### 6.3 Outputs esperados

No próprio notebook, encontram-se:
- comparação de modelos em validação cruzada (boxplot)  
- `best_params_` do `GridSearchCV` e desempenho do melhor estimador  
- matriz de confusão + relatório por classe  
- gráfico de importância de variáveis  
- exemplos reais para validação qualitativa

---

## 7. Notebook 2 — Clustering (Aprendizagem Não Supervisionada)

**Ficheiro:** `notebooks/2_Clustering.ipynb`

### 7.1 Objetivo

Identificar **perfis de jogadores** com base em características de desempenho e potencial, permitindo:
- segmentação de estilos de jogo sem rótulos;
- apoio a decisões de *scouting* (encontrar jogadores semelhantes dentro do mesmo perfil).

### 7.2 Metodologia (pipeline implementado)

1) **Preparação dos dados**  
   - leitura do dataset e exclusão de guarda-redes (foco em jogadores de campo)  
   - seleção de variáveis numéricas para clustering:  
     `pace, shooting, passing, dribbling, defending, physic, overall, potential, age`  
   - remoção de registos com valores em falta (K-Means não suporta NaN)

2) **Normalização (Feature Scaling)**  
   - aplicação de `StandardScaler` para garantir comparabilidade entre variáveis

3) **Escolha do número de clusters (K)**  
   - **Elbow Method** (inércia) e **Silhouette Score** em vários valores de K  
   - seleção final: **K = 4** (`k_optimal = 4`)

4) **Treino e visualização**  
   - `KMeans(n_clusters=4, random_state=42, n_init=10)`  
   - redução dimensional com **PCA (2D)** para visualização dos clusters

5) **Profiling e interpretação**  
   - análise estatística por cluster (médias/medianas)  
   - distribuição de atributos categóricos (ex.: `preferred_foot`, `work_rate`)  
   - visualização avançada com gráfico radar (skills-base: pace, shooting, passing, dribbling, defending, physic)

6) **Aplicação de negócio: ferramenta de scouting**  
   - recomendação de substitutos dentro do mesmo cluster usando **distância euclidiana** em espaço normalizado  
   - exemplo incluído no notebook: recomendações para “Cristiano Ronaldo”, com *wage* e proximidade estatística

### 7.3 Outputs esperados

No próprio notebook, encontram-se:
- curvas Elbow e Silhouette para decisão de K  
- dispersão 2D dos clusters (PCA)  
- tabelas de profiling por cluster  
- radar charts para comparação de perfis  
- demonstração da função de recomendação por similaridade

---

## 8. Notebook 3 — Regras de Associação (Apriori)

**Ficheiro:** `notebooks/3_Regras_Associacao.ipynb`

### 8.1 Objetivo

Descobrir padrões frequentes e regras do tipo **“Se X e Y, então Z”** para:
- caracterizar perfis de alta qualidade (ex.: Elite / High Gold);
- compreender associações entre atributos e posicionamentos;
- suportar decisões de prospeção e reconversão de jogadores.

### 8.2 Metodologia (pipeline implementado)

1) **Feature engineering e discretização**  
   - criação de categorias para *overall* (ex.: `Rating:Elite`, `Rating:High_Gold`, ...)  
   - normalização do `body_type` (ex.: `Body:Lean`, `Body:Stocky`, `Body:Normal`, `Body:Unique`)  
   - categorização de `preferred_foot` e `work_rate` (prefixos `Foot:` e `WR:`)

2) **Matriz transacional**  
   - construção de “cestos” por jogador, combinando:  
     `rating_cat`, `foot_cat`, `work_rate_cat`, `body_cat` + **posições do jogador** (`player_positions`)  
   - codificação *one-hot* com `TransactionEncoder`

3) **Apriori e regras**  
   - extração de itemsets frequentes com `min_support=0.03`  
   - geração de regras por **Lift** (`min_threshold=1.1`)  
   - filtragem adicional por **confiança** (`confidence > 0.4`)  
   - ordenação por Lift (força da associação)

4) **Análise orientada à qualidade**  
   - filtragem de regras cujo consequente aponta para `Rating:Elite` e `Rating:High_Gold`  
   - visualização de regras (dispersão support vs confidence, colorida por lift)

### 8.3 Outputs esperados

No próprio notebook, encontram-se:
- matriz transacional (dimensão: jogadores × itens)  
- top itemsets frequentes por suporte  
- regras filtradas e ordenadas por Lift  
- secção de análise “perfil de elite”  
- visualização gráfica da “força” das regras



