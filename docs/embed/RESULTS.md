# Lumi-Embed — resultados

Gerado por `lumi_embed report` a partir de `results/embed/`. Notas × 100. Células "—" = sem resultado ainda. IC 95 % por bootstrap sobre tarefas; p-valores por bootstrap pareado (unidade = tarefa), como no MTEB-BR [16]. Mesmo protocolo para todos os modelos: mesmas instruções em português (só na query) e comprimento máximo de 512 tokens.

O **lumi-emb** é o checkpoint `M-C` (M-C-base0.75), escolhido no dev pela regra: merge se dev(merge) >= dev(melhor individual); senão o melhor individual (dev mean nDCG@10, desempate Borda). Benchmarks não entram na escolha.

O **lumi-emb-long** é o checkpoint `C3-long`, escolhido no dev curto + longo pela regra: o merge, se a nota média no dev (nDCG@10) supera a do melhor individual; no empate, decide o Borda (empate também no Borda: o merge); senão, o melhor individual. Benchmarks não entram na escolha. A melhor versão do merge M-L (M-L-slerp-C3-long-lumi-emb-t0.25) não o superou.

## Tabela 12 — Visão geral

| Modelo | MTEB-BR Mean22 [IC 95%] | PT STS | PT Cls | PT Ret | PT Rer | MMTEB | MTEB eng v2 | LongEmbed |
|---|---|---|---|---|---|---|---|---|
| R0 | 30.65 [20.79, 40.75] | 42.71 | 43.61 | 0.17 | 52.01 | — | — | — |
| R0e | 28.36 [19.37, 37.57] | 40.63 | 41.61 | 0.20 | 53.80 | — | — | — |
| R1 | — | — | — | — | — | — | — | — |
| C1 | 61.78 [53.61, 69.43] | 77.28 | 55.92 | 77.25 | 85.32 | — | — | — |
| C2 | 61.97 [53.83, 69.65] | 78.62 | 55.78 | 77.15 | 85.07 | — | — | — |
| C2-s2 | 61.71 [53.43, 69.50] | 78.42 | 55.83 | 77.17 | 85.16 | — | — | — |
| C2-s3 | 61.82 [53.64, 69.52] | 78.12 | 55.55 | 77.03 | 85.03 | — | — | — |
| C2-real | 61.74 [53.52, 69.44] | 78.16 | 55.65 | 76.63 | 85.00 | — | — | — |
| C2-syn | 61.14 [52.84, 68.99] | 77.49 | 55.54 | 76.55 | 84.86 | — | — | — |
| C2-nohn | 62.51 [54.27, 70.37] | 80.33 | 55.64 | 77.37 | 85.33 | — | — | — |
| C2-naivehn | 60.69 [52.54, 68.40] | 76.04 | 56.24 | 75.87 | 84.87 | — | — | — |
| C2-ib | 61.88 [53.69, 69.61] | 78.89 | 55.72 | 77.10 | 85.04 | — | — | — |
| C2-direct | 60.73 [52.50, 68.57] | 78.14 | 55.38 | 76.40 | 84.60 | — | — | — |
| C3-long | 62.32 [54.30, 69.91] | 78.55 | 56.32 | 77.75 | 84.68 | — | — | 57.54 |
| C4-anint-a | 59.87 [51.70, 67.77] | 77.91 | 56.46 | 74.89 | 84.04 | — | — | 65.38 |
| C4-anint-b | 58.89 [50.84, 66.77] | 77.20 | 56.39 | 70.90 | 82.32 | — | — | 69.09 |
| C4-anint-bq | — | — | — | — | — | — | — | — |
| C4-ctrl-a | 61.81 [53.79, 69.45] | 78.32 | 56.09 | 77.19 | 84.48 | — | — | 57.96 |
| C4-ctrl-b | 61.83 [53.82, 69.47] | 78.22 | 56.11 | 77.12 | 84.39 | — | — | 58.65 |
| B2a | 61.74 [53.51, 69.50] | 77.45 | 54.39 | 77.41 | 85.05 | — | — | — |
| B2f | 60.89 [52.71, 68.68] | 77.64 | 54.50 | 76.81 | 84.61 | — | — | — |
| M-C | 62.41 [54.27, 70.14] | 79.49 | 55.40 | 77.84 | 85.35 | — | 63.30 | 47.50 |
| M-B | — | — | — | — | — | — | — | — |
| M-L | 62.48 [54.40, 70.10] | 78.80 | 56.21 | 77.87 | 84.91 | — | — | 56.06 |
| M-L2 | — | — | — | — | — | — | — | — |
| M-A | 62.13 [54.18, 69.72] | 78.27 | 56.66 | 77.09 | 84.31 | — | — | 61.23 |
| M-A0 | 62.35 [54.21, 70.02] | 79.14 | 55.84 | 77.66 | 85.07 | — | — | 53.48 |
| lumi-emb | 62.41 [54.27, 70.14] | 79.49 | 55.40 | 77.84 | 85.35 | — | 63.30 | 47.50 |
| lumi-emb-long | 62.32 [54.30, 69.91] | 78.55 | 56.32 | 77.75 | 84.68 | — | — | 57.54 |
| Qwen3-Embedding-4B | 65.53 [57.33, 73.25] | 83.94 | 58.24 | 77.14 | 84.56 | — | — | 80.12 |
| Qwen3-Embedding-8B | 67.35 [59.41, 74.86] | 84.66 | 62.61 | 78.85 | 85.99 | — | — | — |
| Qwen3-Embedding-0.6B | 61.67 [53.93, 69.10] | 79.72 | 52.41 | 74.53 | 83.82 | — | — | — |
| multilingual-e5-large-instruct | 63.65 [55.38, 71.51] | 81.85 | 56.41 | 76.57 | 86.05 | — | — | — |

## Tabela 13 — MTEB-BR por categoria

| Modelo | Classificação (4) | Multilabel (1) | Pares (2) | STS (2) | Clusterização (5) | Retrieval (6) | Reranking (2) |
|---|---|---|---|---|---|---|---|
| R0 | 59.85 | 21.39 | 46.11 | 44.49 | 37.37 | 1.44 | 18.44 |
| R0e | 55.59 | 21.80 | 42.59 | 38.86 | 34.00 | 1.88 | 17.75 |
| R1 | — | — | — | — | — | — | — |
| C1 | 66.88 | 29.57 | 83.75 | 71.89 | 52.78 | 61.75 | 58.17 |
| C2 | 66.64 | 29.62 | 84.56 | 73.66 | 52.85 | 61.83 | 57.71 |
| C2-s2 | 66.79 | 29.84 | 84.55 | 73.51 | 51.63 | 61.86 | 57.63 |
| C2-s3 | 66.66 | 29.22 | 84.26 | 73.41 | 52.59 | 61.74 | 57.72 |
| C2-real | 67.01 | 29.51 | 83.96 | 72.58 | 53.30 | 61.09 | 57.29 |
| C2-syn | 66.60 | 29.92 | 84.19 | 72.83 | 50.32 | 61.39 | 57.38 |
| C2-nohn | 66.98 | 28.61 | 85.66 | 75.92 | 53.52 | 61.92 | 58.27 |
| C2-naivehn | 67.10 | 30.07 | 83.65 | 71.99 | 50.54 | 60.27 | 55.58 |
| C2-ib | 66.46 | 29.53 | 84.78 | 73.92 | 52.37 | 61.89 | 57.66 |
| C2-direct | 67.07 | 28.57 | 84.56 | 73.23 | 49.31 | 60.43 | 57.28 |
| C3-long | 67.73 | 29.99 | 84.00 | 73.13 | 53.00 | 62.45 | 58.07 |
| C4-anint-a | 66.78 | 30.69 | 84.04 | 72.74 | 49.47 | 58.81 | 52.78 |
| C4-anint-b | 66.60 | 30.29 | 83.47 | 71.87 | 50.68 | 55.63 | 50.50 |
| C4-anint-bq | — | — | — | — | — | — | — |
| C4-ctrl-a | 67.37 | 29.32 | 84.29 | 73.33 | 52.45 | 61.60 | 56.95 |
| C4-ctrl-b | 67.34 | 29.36 | 84.23 | 73.23 | 52.51 | 61.71 | 56.88 |
| B2a | 66.75 | 25.87 | 85.62 | 72.95 | 52.50 | 61.69 | 57.78 |
| B2f | 65.52 | 28.12 | 85.75 | 73.42 | 50.27 | 60.68 | 57.79 |
| M-C | 67.34 | 29.63 | 85.03 | 74.78 | 52.90 | 62.18 | 58.36 |
| M-B | — | — | — | — | — | — | — |
| M-L | 67.73 | 29.92 | 84.22 | 73.49 | 53.31 | 62.56 | 58.17 |
| M-L2 | — | — | — | — | — | — | — |
| M-A | 67.73 | 30.11 | 83.98 | 72.93 | 53.51 | 61.72 | 57.12 |
| M-A0 | 67.44 | 29.96 | 84.81 | 74.25 | 53.48 | 61.90 | 57.49 |
| lumi-emb | 67.34 | 29.63 | 85.03 | 74.78 | 52.90 | 62.18 | 58.36 |
| lumi-emb-long | 67.73 | 29.99 | 84.00 | 73.13 | 53.00 | 62.45 | 58.07 |
| Qwen3-Embedding-4B | 63.71 | 36.46 | 87.16 | 80.64 | 64.93 | 62.29 | 58.21 |
| Qwen3-Embedding-8B | 67.13 | 38.96 | 88.24 | 81.24 | 65.27 | 64.81 | 60.07 |
| Qwen3-Embedding-0.6B | 62.66 | 32.56 | 81.38 | 76.22 | 59.64 | 58.22 | 55.39 |
| multilingual-e5-large-instruct | 63.57 | 36.55 | 84.19 | 80.63 | 60.50 | 60.21 | 58.04 |

## Tabela 13b — MTEB-BR por tarefa (seleção; completo em CSV)

| Tarefa | R0 | C1 | C2 | C2-real | C2-syn | lumi-emb | lumi-emb-long | Qwen3-Embedding-4B |
|---|---|---|---|---|---|---|---|---|
| HateBR | 66.57 | 84.79 | 84.82 | 84.64 | 85.24 | 85.26 | 85.56 | 82.81 |
| ToxSynPT | 80.23 | 90.09 | 89.84 | 90.07 | 89.95 | 90.16 | 90.37 | 85.18 |
| FactckBrClassification | 49.15 | 54.09 | 53.13 | 54.17 | 53.32 | 54.56 | 54.48 | 53.75 |
| PortuLexRRIP | 43.44 | 38.55 | 38.76 | 39.15 | 37.89 | 39.38 | 40.53 | 33.09 |
| BrighterEmotionMultilabelClassification | 21.39 | 29.57 | 29.62 | 29.51 | 29.92 | 29.63 | 29.99 | 36.46 |
| AssinRTE | 52.40 | 81.00 | 82.12 | 81.47 | 82.06 | 83.34 | 81.65 | 86.03 |
| InferBR | 39.81 | 86.50 | 87.00 | 86.46 | 86.32 | 86.73 | 86.35 | 88.29 |
| AssinSTS | 45.40 | 68.27 | 70.75 | 69.02 | 70.03 | 72.67 | 70.38 | 79.77 |
| Assin2STS | 43.59 | 75.51 | 76.57 | 76.14 | 75.62 | 76.89 | 75.89 | 81.52 |
| WikipediaPTCategoriesClusteringP2P | 49.58 | 60.89 | 61.86 | 62.36 | 58.19 | 59.24 | 60.81 | 76.21 |
| MedPTClustering | 55.35 | 68.15 | 66.38 | 66.88 | 65.36 | 65.15 | 64.78 | 81.50 |
| JurisTCUClusteringP2P | 11.69 | 31.81 | 32.03 | 30.47 | 29.96 | 32.21 | 32.63 | 28.27 |
| SciELOClusteringP2P | 38.76 | 60.82 | 59.39 | 62.45 | 55.53 | 62.52 | 61.47 | 74.08 |
| StackoverflowPtClustering | 31.49 | 42.24 | 44.61 | 44.35 | 42.57 | 45.37 | 45.31 | 64.58 |
| Quati | 0.00 | 60.06 | 60.67 | 59.40 | 60.71 | 61.14 | 61.52 | 60.76 |
| JurisTCU | 0.78 | 60.90 | 61.08 | 59.83 | 60.62 | 60.91 | 59.62 | 61.36 |
| BRTaxQAR | 1.37 | 21.25 | 21.07 | 20.15 | 20.34 | 21.18 | 22.38 | 28.86 |
| FaQuADIR | 3.41 | 81.31 | 82.35 | 80.07 | 83.17 | 81.43 | 82.74 | 80.70 |
| MedPTRetrieval | 2.13 | 78.88 | 77.62 | 79.33 | 76.77 | 79.40 | 80.39 | 77.62 |
| FaqBacenRetrieval | 0.95 | 68.08 | 68.22 | 67.76 | 66.72 | 69.03 | 68.03 | 64.42 |
| QuatiReranking | 19.65 | 60.55 | 60.14 | 60.16 | 59.48 | 60.96 | 60.77 | 60.57 |
| JurisTCUReranking | 17.23 | 55.78 | 55.28 | 54.43 | 55.28 | 55.77 | 55.37 | 55.85 |

## Variação entre sementes (C2)

| Métrica | C2 | C2-s2 | C2-s3 | Média | Desvio-padrão |
|---|---|---|---|---|---|
| MTEB-BR Mean22 | 61.97 | 61.71 | 61.82 | 61.83 | 0.13 |
| Classificação (4) | 66.64 | 66.79 | 66.66 | 66.70 | 0.08 |
| Multilabel (1) | 29.62 | 29.84 | 29.22 | 29.56 | 0.31 |
| Pares (2) | 84.56 | 84.55 | 84.26 | 84.46 | 0.17 |
| STS (2) | 73.66 | 73.51 | 73.41 | 73.52 | 0.12 |
| Clusterização (5) | 52.85 | 51.63 | 52.59 | 52.36 | 0.64 |
| Retrieval (6) | 61.83 | 61.86 | 61.74 | 61.81 | 0.07 |
| Reranking (2) | 57.71 | 57.63 | 57.72 | 57.69 | 0.05 |
| PT STS | 78.62 | 78.42 | 78.12 | 78.39 | 0.25 |
| PT Cls | 55.78 | 55.83 | 55.55 | 55.72 | 0.15 |
| PT Ret | 77.15 | 77.17 | 77.03 | 77.12 | 0.08 |
| PT Rer | 85.07 | 85.16 | 85.03 | 85.09 | 0.07 |

Mesma receita e mesmos dados; muda só a semente. Diferenças entre checkpoints menores que cerca de 2 desvios-padrão não se distinguem da variação entre execuções.

## Tabela 14 — Comparação com modelos correspondentes

| Modelo | Relação | MTEB-BR Mean22 | MTEB-PT (STS/Cls/Ret/Rer) | MMTEB | LongEmbed |
|---|---|---|---|---|---|
| lumi-emb-long (este trabalho) | Modelo publicado (até 8k tokens) | 62.32 | 78.5 / 56.3 / 77.7 / 84.7 | — | 57.54 |
| lumi-emb (este trabalho) | Versão curta (até 512 tokens) | 62.41 | 79.5 / 55.4 / 77.8 / 85.4 | — | 47.50 |
| R0 (este trabalho) | Ponto de partida | 30.65 | 42.7 / 43.6 / 0.2 / 52.0 | — | — |
| Qwen3-Embedding-4B | Mesmo porte, Transformer, líder aberto em PT | 65.53 (medido) | 83.9 / 58.2 / 77.1 / 84.6 (medido) | a medir | 80.12 (medido) |
| Qwen3-Embedding-8B | Líder aberto no MTEB-BR | 67.35 (medido) | 84.7 / 62.6 / 78.9 / 86.0 (medido) | 70.58 [10] | a medir |
| Qwen3-Embedding-0.6B | Baseline pequeno | 61.67 (medido) | 79.7 / 52.4 / 74.5 / 83.8 (medido) | 64.33 [9] | a medir |
| multilingual-e5-large-instruct | Baseline multilíngue clássico | 63.65 (medido) | 81.8 / 56.4 / 76.6 / 86.0 (medido) | a medir | a medir |
| gte-multilingual-base | Baseline multilíngue | a medir | 80.4 / 50.2 / 76.9 / 84.2 [17] | a medir | a medir |
| llama-embed-nemotron-8b | Mesma família NVIDIA; receita aberta | a medir | a medir | 69.46 [10] | a medir |
| Mamba2 1.3B / Codestral Mamba2 7B | Recorrentes puros | — | — | 55.2 / 59.4 (eixo tarefa) [5] | 40.8 / 44.5 [5] |

Valores com referência entre colchetes vêm da literatura (ver o plano); "(medido)" = avaliado aqui com o mesmo protocolo; "a medir" = ainda não avaliado.

## Tabela 14b — Comparação pareada no MTEB-BR

| Comparação | Δ Mean22 [IC 95%] | p | Vitórias (tarefas) |
|---|---|---|---|
| lumi-emb-long − Qwen3-Embedding-4B | -3.21 [-6.35, -0.27] | 0.031 | 10/22 |
| lumi-emb-long − Qwen3-Embedding-8B | -5.03 [-7.61, -2.58] | < 0.001 | 3/22 |
| lumi-emb-long − Qwen3-Embedding-0.6B | +0.65 [-1.97, +3.13] | 0.600 | 13/22 |
| lumi-emb-long − multilingual-e5-large-instruct | -1.33 [-3.86, +1.10] | 0.297 | 10/22 |
| lumi-emb-long − lumi-emb | -0.09 [-0.50, +0.32] | 0.705 | 10/22 |
| lumi-emb − Qwen3-Embedding-4B | -3.13 [-6.21, -0.29] | 0.030 | 10/22 |
| lumi-emb − Qwen3-Embedding-8B | -4.95 [-7.57, -2.53] | < 0.001 | 3/22 |
| lumi-emb − Qwen3-Embedding-0.6B | +0.74 [-1.92, +3.14] | 0.560 | 14/22 |
| lumi-emb − multilingual-e5-large-instruct | -1.25 [-3.74, +1.05] | 0.309 | 10/22 |
| C2 − Qwen3-Embedding-4B | -3.56 [-6.60, -0.76] | 0.012 | 6/22 |

## MLDR-pt com documentos de até 8k tokens

| Modelo | MLDR-pt, 512 tokens | MLDR-pt, 8k tokens |
|---|---|---|
| lumi-emb | 61.99 | 47.88 |
| C3-long | 64.78 | 75.68 |
| C4-anint-a | 61.23 | 75.94 |
| C4-anint-b | 60.59 | 76.03 |
| C4-ctrl-a | 63.34 | 74.24 |
| C4-ctrl-b | 63.27 | 74.24 |
| M-A | 64.39 | 76.00 |
| M-A0 | 62.74 | 62.74 |
| M-L | 63.99 | 73.94 |
| lumi-emb-long | 64.78 | 75.68 |
| Qwen3-Embedding-4B | 66.92 | 80.23 |

MultiLongDocRetrieval em português (documentos longos da Wikipédia e do mC4). No MTEB-PT ele é avaliado com 512 tokens, como todo o protocolo; aqui, também com os documentos em até 8k tokens.

## LongEmbed por comprimento (tokens)

| Modelo | Tarefa | 256 | 512 | 1024 | 2048 | 4096 | 8192 | 16384 | 32768 |
|---|---|---|---|---|---|---|---|---|---|
| lumi-emb | Passkey | 96 | 96 | 100 | 100 | 100 | 100 | 66 | 48 |
| lumi-emb | Needle | 80 | 82 | 72 | 78 | 50 | 22 | 0 | 4 |
| C3-long | Passkey | 90 | 96 | 100 | 100 | 100 | 100 | 96 | 48 |
| C3-long | Needle | 88 | 86 | 88 | 90 | 82 | 48 | 2 | 4 |
| C4-anint-a | Passkey | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 52 |
| C4-anint-a | Needle | 94 | 98 | 92 | 92 | 94 | 86 | 36 | 4 |
| C4-anint-b | Passkey | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 64 |
| C4-anint-b | Needle | 90 | 94 | 90 | 90 | 94 | 88 | 54 | 8 |
| C4-ctrl-a | Passkey | 94 | 96 | 100 | 100 | 100 | 100 | 98 | 44 |
| C4-ctrl-a | Needle | 86 | 86 | 86 | 90 | 86 | 58 | 2 | 4 |
| C4-ctrl-b | Passkey | 96 | 96 | 100 | 100 | 100 | 100 | 98 | 50 |
| C4-ctrl-b | Needle | 86 | 88 | 86 | 90 | 86 | 58 | 2 | 6 |
| M-A | Passkey | 98 | 96 | 100 | 100 | 100 | 100 | 100 | 48 |
| M-A | Needle | 92 | 94 | 88 | 90 | 90 | 72 | 8 | 4 |
| M-A0 | Passkey | 98 | 98 | 100 | 100 | 100 | 100 | 88 | 44 |
| M-A0 | Needle | 86 | 86 | 84 | 90 | 68 | 34 | 0 | 4 |
| M-L | Passkey | 90 | 96 | 100 | 100 | 100 | 100 | 92 | 50 |
| M-L | Needle | 86 | 86 | 86 | 90 | 78 | 40 | 2 | 4 |
| lumi-emb-long | Passkey | 90 | 96 | 100 | 100 | 100 | 100 | 96 | 48 |
| lumi-emb-long | Needle | 88 | 86 | 88 | 90 | 82 | 48 | 2 | 4 |
| Qwen3-Embedding-4B | Passkey | 100 | 98 | 98 | 94 | 100 | 96 | 90 | 96 |
| Qwen3-Embedding-4B | Needle | 84 | 76 | 58 | 60 | 86 | 82 | 74 | 82 |

## Estágio AnInter: critério para virar o lumi-emb-long

Etapa escolhida só pelo dev curto + dev de agulha: **C4-anint-b** (média no dev: C4-anint-a 0.9597, C4-anint-b 0.9682). O critério foi fixado antes do treino (DECISIONS.md).

| Critério | C4-anint-b | C3-long | Exigência | Passa |
|---|---|---|---|---|
| LongEmbed | 69.09 | 57.54 | maior | sim |
| MLDR-pt, 8k tokens | 76.03 | 75.68 | maior | sim |
| MTEB-BR Mean22 | 58.89 | 62.32 | sem perda significativa (Δ -3.43 [-5.12, -1.84], p = < 0.001) | **não** |

**Reprovado:** o lumi-emb-long continua o C3-long; o C4-anint-b fica como ablação.

## AnInter contra o controle (mesmos dados e custo, sem emendas como positivo)

Cada lado na etapa escolhida pelo dev (média no dev do controle: C4-ctrl-a 0.7984, C4-ctrl-b 0.7996). A leitura foi fixada antes do treino do controle (DECISIONS.md).

| Tarefa | C4-anint-b (AnInter) | C4-ctrl-b (controle) | C3-long | AnInter − controle |
|---|---|---|---|---|
| LongEmbed | 69.09 | 58.65 | 57.54 | +10.44 |
| MLDR-pt, 8k tokens | 76.03 | 74.24 | 75.68 | +1.79 |
| MTEB-BR Mean22 | 58.89 | 61.83 | 62.32 | -2.94 [-4.57, -1.49] (p = < 0.001) |

**O ganho no contexto longo vem do método:** o AnInter supera o controle no LongEmbed e no MLDR-pt em 8k.

## Estudo de pooling (C3-long, sem treino)

Pesos do C3-long; só muda como o embedding sai do modelo, na inferência. `chunk`: média dos embeddings (EOS) de blocos de 512 ou 2048 tokens, pesada pelo tamanho do bloco. `multi_eos`: uma passada só, com um EOS depois de cada bloco, e média dos estados nesses EOS (cada um resume o texto até ali). `mean`: média de todos os tokens. No `chunk` e no `multi_eos`, textos que cabem num bloco dão o mesmo embedding do EOS. Escolha (fixada antes de rodar): a maior média no dev de agulha, entre as variantes que superam o EOS nele e não perdem no dev curto (média de bitext, retrieval e STS; tolerância de 0,001).

| Variante | dev curto (média) | needle_2k | needle_4k | needle_8k | agulha (média) | Elegível |
|---|---|---|---|---|---|---|
| `C3-long` | 0.9764 | 0.7023 | 0.5505 | 0.4697 | 0.5742 | referência (EOS) |
| `C3-long@mean` | 0.7094 | 0.1326 | 0.1001 | 0.0891 | 0.1073 | não |
| `C3-long@chunk` | 0.9762 | 0.4359 | 0.2971 | 0.1960 | 0.3097 | não |
| `C3-long@chunk2048` | 0.9764 | 0.7021 | 0.4790 | 0.3235 | 0.5015 | não |
| `C3-long@multi_eos` | 0.9764 | 0.4989 | 0.3512 | 0.2482 | 0.3661 | não |
| `C3-long@multi_eos2048` | 0.9764 | 0.7021 | 0.4808 | 0.3375 | 0.5068 | não |

Nenhuma variante supera o EOS no dev de agulha sem perder no dev curto: o pooling continua o EOS.

## Interpolação com o AnInter (M-A e M-A0, sem treino)

M-A: C3-long com o C4-anint-b; M-A0: lumi-emb com o C4-anint-b. t é quanto do C4-anint-b entra. A regra de escolha foi fixada antes de rodar (DECISIONS.md).

| Merge | Versão | agulha (média) | dev difícil (média) |  |
|---|---|---|---|---|
| M-A | `C3-long` | 0.5742 | 0.9547 |  |
| M-A | `C4-anint-b` | 0.9664 | 0.9163 |  |
| M-A | `C3-long-C4-anint-b-t0.25` | 0.7388 | 0.9523 | escolhida |
| M-A | `C3-long-C4-anint-b-t0.5` | 0.8770 | 0.9407 |  |
| M-A | `C3-long-C4-anint-b-t0.75` | 0.9495 | 0.9288 |  |
| M-A0 | `C3-long` | 0.5742 | 0.9545 |  |
| M-A0 | `lumi-emb` | 0.4539 | 0.9528 |  |
| M-A0 | `C4-anint-b` | 0.9667 | 0.9178 |  |
| M-A0 | `lumi-emb-C4-anint-b-t0.25` | 0.6662 | 0.9555 | escolhida |
| M-A0 | `lumi-emb-C4-anint-b-t0.5` | 0.8635 | 0.9447 |  |
| M-A0 | `lumi-emb-C4-anint-b-t0.75` | 0.9443 | 0.9291 |  |

| Modelo | LongEmbed | MLDR-pt, 8k tokens | MTEB-BR Mean22 |
|---|---|---|---|
| lumi-emb | 47.50 | 47.88 | 62.41 |
| C3-long | 57.54 | 75.68 | 62.32 |
| M-A | 61.23 | 76.00 | 62.13 |
| M-A0 | 53.48 | 62.74 | 62.35 |
| C4-anint-b | 69.09 | 76.03 | 58.89 |

Maior média na agulha: **M-A**. Critério para virar o lumi-emb-long (o mesmo do AnInter):

| Critério | M-A | C3-long | Exigência | Passa |
|---|---|---|---|---|
| LongEmbed | 61.23 | 57.54 | maior | sim |
| MLDR-pt, 8k tokens | 76.00 | 75.68 | maior | sim |
| MTEB-BR Mean22 | 62.13 | 62.32 | sem perda significativa (Δ -0.19 [-0.48, +0.15], p = 0.240) | sim |

**Aprovado:** o M-A pode substituir o C3-long como lumi-emb-long.

## Sensibilidade à contaminação

A auditoria posterior (`results/embed/contamination/audit.md`) achou textos de treino que coincidem com textos destas tarefas, que o índice usado no filtro não cobria: Quati, BRTaxQAR, FaQuADIR, QuatiReranking. São no máximo 0,1 % dos exemplos de cada conjunto. Para medir o efeito, a média é refeita sem essas tarefas, e a comparação pareada é repetida.

| Modelo | Mean22 | Mean18 (sem as 4) | lumi-emb-long − modelo (22) | lumi-emb-long − modelo (18) | p (18) |
|---|---|---|---|---|---|
| lumi-emb-long | 62.32 | 63.53 | — | — | — |
| lumi-emb | 62.41 | 63.79 | -0.09 | -0.26 [-0.71, +0.20] | 0.283 |
| C2 | 61.97 | 63.28 | +0.35 | +0.25 [-0.29, +0.81] | 0.366 |
| Qwen3-Embedding-4B | 65.53 | 67.27 | -3.21 | -3.73 [-7.46, -0.20] | 0.039 |
| Qwen3-Embedding-8B | 67.35 | 68.85 | -5.03 | -5.32 [-8.33, -2.45] | < 0.001 |
| Qwen3-Embedding-0.6B | 61.67 | 63.15 | +0.65 | +0.38 [-2.73, +3.35] | 0.787 |
| multilingual-e5-large-instruct | 63.65 | 65.89 | -1.33 | -2.36 [-5.20, +0.54] | 0.110 |

## Tabela 15 — Ablações (MTEB-BR)

| ID | Pergunta | Comparação | Δ Mean22 [IC 95%] | p | Tarefas |
|---|---|---|---|---|---|
| A1 | O estágio S1 é necessário? | C2 − C2-direct | +1.24 [+0.58, +1.98] | < 0.001 | 22 |
| S2 | O S2 (negativos difíceis) melhora o C1? | C2 − C1 | +0.19 [-0.24, +0.64] | 0.394 | 22 |
| A2 | Só dados reais no S2 | C2 − C2-real | +0.23 [-0.27, +0.68] | 0.349 | 22 |
| A2 | Só dados sintéticos no S2 | C2 − C2-syn | +0.83 [+0.38, +1.36] | < 0.001 | 22 |
| A2 | Reais contra sintéticos | C2-real − C2-syn | +0.60 [-0.17, +1.49] | 0.138 | 22 |
| A3 | Sem negativos difíceis | C2 − C2-nohn | -0.55 [-1.12, +0.02] | 0.058 | 22 |
| A3 | Top-k ingênuo | C2 − C2-naivehn | +1.28 [+0.61, +1.97] | < 0.001 | 22 |
| A4 | In-batch + máscara de falso negativo | C2 − C2-ib | +0.09 [-0.13, +0.35] | 0.459 | 22 |
| A5 | Bidirecional (atenção) | B2a − C2 | -0.23 [-0.79, +0.28] | 0.392 | 22 |
| A5 | Bidirecional (atenção + BiMamba) | B2f − C2 | -1.08 [-1.82, -0.34] | 0.005 | 22 |
| A7 | Echo embeddings sem treino | R0e − R0 | -2.30 [-4.54, -0.32] | 0.021 | 22 |
| A9 | Merge causal vs C2 | M-C − C2 | +0.44 [-0.05, +0.90] | 0.074 | 22 |
| A13 | Contexto longo | C3-long − C2 | +0.35 [-0.11, +0.80] | 0.137 | 22 |

No A2, os conjuntos do S2 não têm o mesmo tamanho: S2-real e S2-syn ficaram menores que o S2 completo e diferentes entre si (tamanhos em `data/embed/sets/manifest.json` e no DATA_CARD). A versão na mesma escala, prevista no plano, ainda não rodou.

## Hipóteses pré-registradas: situação

| ID | Hipótese | Teste | Δ [IC 95%] | p | Situação |
|---|---|---|---|---|---|
| H1 | Paridade prática com Transformers de porte similar | C2 − Qwen3-Embedding-4B | -3.56 [-6.60, -0.76] | 0.012 | Refutada |
| H2 | O S1 melhora o resultado final | C2 − C2-direct | +1.24 [+0.58, +1.98] | < 0.001 | Não refutada |
| H3 | Reais ajudam mais nas tarefas nativas | C2-real − C2-syn | +0.60 [-0.17, +1.49] | 0.138 | Não refutada |
| H4 | Negativos positive-aware superam o top-k ingênuo | C2 − C2-naivehn | +1.28 [+0.61, +1.97] | < 0.001 | Não refutada |
| H5 | O bidirecional melhora a média | B2a − C2; B2f − C2 | -0.23 [-0.79, +0.28]; -1.08 [-1.82, -0.34] | 0.392; 0.005 | Refutada |
| H6 | O merge supera o melhor checkpoint individual (dev) | M-C (M-C-base0.75) − C2-real, nDCG@10 no dev | +0.08 | — | Não refutada |
| H7 | Vantagem relativa em entradas longas | C3-long − Qwen3-Embedding-4B, LongEmbed | -22.58 | — | Refutada |

"Refutada" / "Não refutada" aplicam o critério de falseamento do plano; "—" = falta executar. H6 usa o dev (critério do plano), sem IC.

## Dev set (seleção de checkpoints)

| Checkpoint | dev nDCG@10 médio | Passos | Minutos de treino | Observação |
|---|---|---|---|---|
| C1 | 0.9740 | 139 | 274.0 |  |
| C2 | 0.9767 | 937 | 246.6 |  |
| C2-s2 | 0.9768 | 937 | 245.8 |  |
| C2-s3 | 0.9764 | 937 | 247.3 |  |
| C2-real | 0.9771 | 711 | 187.6 |  |
| C2-syn | 0.9726 | 579 | 157.8 |  |
| C2-nohn | 0.9768 | 937 | 176.7 |  |
| C2-naivehn | 0.9580 | 937 | 426.2 |  |
| C2-ib | 0.9778 | 937 | 529.1 |  |
| C2-direct | 0.9707 | 937 | 428.9 |  |
| C3-long | 0.9756 | 755 | 850.4 |  |
| C4-anint-a | 0.9597 | 1071 | 397.5 | dev curto + agulha (outra escala) |
| C4-anint-b | 0.9682 | 1071 | 187.3 | dev curto + agulha (outra escala) |
| C4-ctrl-a | 0.7984 | 1071 | 478.5 | dev curto + agulha (outra escala) |
| C4-ctrl-b | 0.7996 | 1071 | 266.7 | dev curto + agulha (outra escala) |
| B2a | 0.9760 | 937 | 455.2 |  |
| B2f | 0.9746 | 937 | 682.2 |  |
| M-C | 0.9779 | — | — | = M-C-base0.75 |
| M-L | 0.9756 | — | — | = M-L-slerp-C3-long-lumi-emb-t0.25 |
| M-L2 | 0.9755 | — | — | = M-L2-slerp-lumi-emb-long-C2-nohn-t0.25 |
| M-A | 0.8456 | — | — | = M-A-interp-C3-long-C4-anint-b-t0.25; dev difícil + agulha (outra escala) |
| M-A0 | 0.8109 | — | — | = M-A0-interp-lumi-emb-C4-anint-b-t0.25; dev difícil + agulha (outra escala) |
| lumi-emb | 0.9779 | — | — | = M-C (M-C-base0.75) |
| lumi-emb-long | 0.9756 | 755 | 850.4 | = C3-long |

## Grade do merge M-C (dev)

| Candidato | dev nDCG@10 | Borda |  |
|---|---|---|---|
| M-C-base0.75 | 0.9779 | 21.0 | escolhido |
| M-C-slerp-C2-real-C2-syn-t0.25 | 0.9778 | 25.5 |  |
| C2-real | 0.9771 | 23.0 | melhor individual |
| M-C-slerp-C2-real-C2-syn-t0.5 | 0.9770 | 21.0 |  |
| C2-s2 | 0.9768 | 23.0 |  |
| C2 | 0.9767 | 20.5 |  |
| C2-s3 | 0.9764 | 16.0 |  |
| M-C-avg | 0.9764 | 18.0 |  |
| M-C-slerp-C2-real-C2-syn-t0.75 | 0.9741 | 10.0 |  |
| M-C-base0.5 | 0.9739 | 11.0 |  |
| C2-syn | 0.9726 | 9.0 |  |
| M-C-base0.25 | 0.9608 | 0.0 |  |

## Grade do merge M-L (dev)

| Candidato | dev nDCG@10 | Borda |  |
|---|---|---|---|
| C3-long | 0.9756 | 8.5 | melhor individual |
| M-L-slerp-C3-long-lumi-emb-t0.25 | 0.9756 | 7.5 | escolhido |
| M-L-slerp-C3-long-lumi-emb-t0.5 | 0.9753 | 12.0 |  |
| M-L-avg | 0.9748 | 13.0 |  |
| M-L-slerp-C3-long-lumi-emb-t0.75 | 0.9689 | 7.5 |  |
| lumi-emb | 0.9572 | 11.5 |  |

## Grade do merge M-L2 (dev)

| Candidato | dev nDCG@10 | Borda |  |
|---|---|---|---|
| lumi-emb-long | 0.9756 | 9.5 | melhor individual |
| M-L2-slerp-lumi-emb-long-C2-nohn-t0.25 | 0.9755 | 11.5 | escolhido |
| M-L2-avg | 0.9731 | 12.5 |  |
| M-L2-slerp-lumi-emb-long-C2-nohn-t0.5 | 0.9731 | 13.5 |  |
| M-L2-slerp-lumi-emb-long-C2-nohn-t0.75 | 0.9704 | 8.5 |  |
| C2-nohn | 0.9628 | 4.5 |  |

