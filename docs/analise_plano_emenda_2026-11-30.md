# Emenda ao plano de análise do β — 2026-11-30

Plano original: `GOALS.md` → *GOALS 3 → Evaluation* (branch `claude/analise-resultados-zip-ca72b4`), congelado em
2026-10-26 e emendado em 2026-10-28. **Esta emenda foi escrita e commitada antes de carregar os resultados finais
(RMSE de β ou de velocidades por modelo e pista).**

## O que mudou desde o plano
1. **5x3 chegou a 30/30** (as 2 tentativas de reposição rodaram; `STATUS` = `DONE`). O ledger final tem 30 aprovadas
   e 3 reprovadas; os modelos 1–28 são idênticos (hash) aos analisados antes.
2. **Braço novo `5x1`**: β evoluído sozinho (MISO, 1 saída, em graus), 30/30 aprovados, `DONE`. Tentativas: 30
   aprovadas, 1 reprovada (RMSE de aprovação 1,2·10¹³) e 5 `crashed` por `MemoryError` (todas em 27/11 às 21:45, RAM do PC
   do laboratório esgotada; elas sozinhas completaram 5 falhas seguidas e a campanha foi retomada).

## Decisões
- **D1 — 5x3 com 30 modelos (principal).** Remove-se o `ACEITAR = {"5x3": 28}`. Como **sensibilidade**, repetem-se Q1–Q3
  só com os modelos 1–28 do 5x3 (o conjunto antes aceito); reporta-se se alguma conclusão muda.
- **D2 — Estimador C = saída do 5x1 (`C_out`) e pergunta Q4**, no mesmo molde da Q1 (Mann–Whitney U, bilateral,
  α = 0,05, Holm sobre as 3 pistas de teste, diferença de medianas com IC95 % bootstrap de 10 000 reamostragens e δ de
  Cliff; convenção g1 − g2, g1 = C):
  - **Q4a**: RMSE_β de `C_out` vs `A` (5x2 → atan2).
  - **Q4b**: RMSE_β de `C_out` vs `B_out` (3ª saída do 5x3).
  Não há Q2 para o 5x1 (ele não prevê v_x nem v_y).
- **D3 — Janela de avaliação do 5x1 (corrigida em 30/11 depois de a outra sessão apontar o erro).** Os braços MIMO
  descartam sozinhos, em cada modelo, as primeiras amostras (o comprimento do `yp` varia de modelo para modelo: ex. Wang 3.1,
  12 501 a 12 674). O Free-Run do 5x1 (MISO) **não** descarta: as primeiras amostras de `yp` são cópia de `yd`
  (condição inicial), de 88 a 276 conforme o modelo. Versão inicial desta emenda: corte fixo de 155 amostras —
  **errado**, porque deixava amostras copiadas (erro zero) na janela dos modelos com atraso maior. Regra correta,
  adotada no notebook: descartar, **por modelo**, tudo até a 1ª amostra em que `yp ≠ yd`, de modo que cada modelo
  de cada braço é avaliado a partir da sua própria 1ª amostra realmente prevista (mesmo critério dos MIMO). Efeito
  medido da correção: medianas do C_out mudam até 0,004°, nenhuma das 21 conclusões das pistas de teste muda. As colunas do
  relatório de treino do 5x1 (`RMSE_beta_out_deg`) incluem as amostras copiadas e **não** entram nos testes; o notebook
  recalcula tudo dos `.npz`.
- **D4 — Evidência principal inalterada:** RMSE_β nas pistas de teste Wang 3.1, 8.1 e 3.2. Wang 2.2 (gate) e Wang 2.1
  (treino) seguem exploratórias, fora da correção de Holm — agora com mais motivo: cada braço usa um critério de
  aprovação diferente (5x1 = só β; 5x2 = só v_x e v_y; 5x3 = média de v_x, v_y e β).
- **D5 — Divergências** (`ok == False`) continuam saindo das estatísticas da pista e sendo contadas e reportadas por
  braço e pista.
- **D6 — Regime:** a análise por quartil de v_x não se aplica ao `C_out` (não há v_x predito); só a de |β|.

## O que eu já tinha visto dos resultados finais
Somente: ledgers (status, tempos, RMSE de aprovação), contagem de arquivos, formas dos arrays `.npz` e a igualdade
exata do β de referência entre o 5x1 e o 5x2 no trecho final. **Nenhum** RMSE de β ou de velocidade por pista de teste,
nem mediana ou gráfico dos braços.

## Implementação
`notebooks/E2_analise_beta.ipynb` (portado da branch de análise e adaptado a D1–D6), escrevendo em
`results/e2/t48/analise_30modelos/` (fora do git). A pasta antiga `analise/` (28 modelos do 5x3) fica como estava,
superada por esta.

## Nota de transparência (acrescentada depois da execução, mesmo dia)
Entre 17:43 e 17:47 de 30/11, **outra sessão do projeto já havia calculado resultados do 5x1** (tabelas em
`results/e2/t48/analise/` e `analise_extra/`), antes de esta emenda ser commitada (17:50) e de eu rodar o notebook.
Portanto o 5x1 **não pode ser tratado como estritamente pré-especificado**: as comparações com o 5x1 (**Q4a e Q4b**)
passam a ser reportadas como **exploratórias**. A parte confirmatória é Q1–Q3 (plano congelado de 26/10, 5x3 com 30).
A sensibilidade com 28 modelos e o alinhamento D3 seguem como descritos. As conclusões numéricas não mudam; muda só o rótulo.
As análises com a referência corrigida do deslocamento de v_y também são exploratórias (calculadas depois de ver resultados).
