# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["python-pptx==1.0.2", "matplotlib==3.10.8"]
# ///
"""Gera o deck de defesa do TCC (dist/apresentacao/defesa_tcc.pptx) a partir das figuras e tabelas da monografia.

A saída fica em dist/ (ignorado pelo git): o deck embute sobreposicao_beta.pdf, derivada dos dados da parceria.

    uv run scripts/apresentacao_pptx.py
    uv run scripts/apresentacao_pptx.py --somente-figuras
"""

import argparse
import re
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402
from pptx import Presentation  # noqa: E402
from pptx.dml.color import RGBColor  # noqa: E402
from pptx.enum.shapes import MSO_SHAPE  # noqa: E402
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN  # noqa: E402
from pptx.util import Inches, Pt  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
SAIDA = ROOT / "dist" / "apresentacao" / "defesa_tcc.pptx"
IMG = ROOT / "dist" / "apresentacao" / "img"
AZUL, VERDE = RGBColor(0x11, 0x55, 0x95), RGBColor(0x00, 0x90, 0x44)
TEXTO, CINZA, FAIXA = RGBColor(0x1D, 0x1D, 0x1B), RGBColor(0x6B, 0x6B, 0x6B), RGBColor(0xF2, 0xF2, 0xF2)
BRANCO = RGBColor(0xFF, 0xFF, 0xFF)
FONTE = "Calibri"
FIGURAS = {
    "bicicleta": "monografia/figuras/diagramas/modelo_bicicleta.pdf",
    "mggp": "monografia/figuras/diagramas/individuo_mggp.pdf",
    "box_beta": "monografia/figuras/rmse_beta_boxplot.pdf",
    "box_vel": "monografia/figuras/rmse_vxvy_boxplot.pdf",
    "sobreposicao": "monografia/figuras/dados/sobreposicao_beta.pdf",
    "logo": "monografia/imgs/logoUFLA.pdf",
}
EQUACOES = {
    "eq_beta": r"$\beta = \mathrm{atan2}(v_y,\, v_x) \approx v_y / v_x$",
    "eq_cin": r"$\dot{\beta} \approx a_y / v_x - \dot{\psi}$",
}
INCLUIR_SOBREPOSICAO = True
LATEX = [("{,}", ","), ("$-$", "−"), ("$<$", "<"), ("\\dot\\psi", "ψ̇"), ("\\hat v_y", "v̂_y"),
         ("\\sigma_\\beta", "σ_β"), ("\\bar\\beta", "β̄"), ("\\beta", "β"), ("\\pm", "±"), ("\\times", "×"),
         ("\\%", "%"), ("\\mathrm{", ""), ("\\textit{", ""), ("\\textbf{", ""), ("\\text{", ""), ("~", " "),
         ("$", ""), ("{", ""), ("}", ""), ("\\", "")]
TEXTOS: list[str] = []


def rasteriza():
    """PDFs das figuras -> PNG (pdftoppm, 300 dpi); equações -> PNG (mathtext, 28 pt, fundo transparente)."""
    IMG.mkdir(parents=True, exist_ok=True)
    for chave, rel in FIGURAS.items():
        pdf = ROOT / rel
        if not pdf.exists():
            sys.exit(f"PDF ausente: {pdf}")
        subprocess.run(["pdftoppm", "-r", "300", "-png", "-singlefile", str(pdf), str(IMG / chave)], check=True)
    for chave, expr in EQUACOES.items():
        fig = plt.figure(figsize=(0.1, 0.1))
        fig.text(0, 0, expr, fontsize=28, color=f"#{TEXTO}")
        fig.savefig(IMG / f"{chave}.png", dpi=300, transparent=True, bbox_inches="tight", pad_inches=0.05)
        plt.close(fig)


def escreve(paragrafo, texto, tamanho, cor, negrito=False):
    """Adiciona `texto` ao parágrafo; `_x` vira subscrito. Registra o texto em TEXTOS."""
    TEXTOS.append(texto)
    for parte in re.split(r"(_\w)", texto):
        if not parte:
            continue
        sub = parte.startswith("_")
        # Calibri não desenha o ponto de "ψ̇" (letra + acento combinante): essas duas letras vão em Cambria Math.
        for pedaco in [parte[1:]] if sub else re.split(r"(.[̀-ͯ])", parte):
            if not pedaco:
                continue
            run = paragrafo.add_run()
            run.text = pedaco
            acento = re.fullmatch(r".[̀-ͯ]", pedaco) is not None
            run.font.name, run.font.size, run.font.bold = "Cambria Math" if acento else FONTE, Pt(tamanho), negrito
            run.font.color.rgb = cor
            if sub:
                run._r.get_or_add_rPr().set("baseline", "-25000")


def novo(prs):
    return prs.slides.add_slide(prs.slide_layouts[6])


def caixa(slide, esq, topo, larg, alt, textos, tamanho, cor, negrito=False, alinha=PP_ALIGN.LEFT,
          ancora=MSO_ANCHOR.TOP, depois=0, prefixo=""):
    """Caixa de texto com um parágrafo por item de `textos`."""
    tb = slide.shapes.add_textbox(Inches(esq), Inches(topo), Inches(larg), Inches(alt))
    tf = tb.text_frame
    tf.word_wrap, tf.vertical_anchor = True, ancora
    for i, t in enumerate(textos):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = alinha
        p.space_after = Pt(depois)
        escreve(p, prefixo + t, tamanho, cor, negrito)
    return tb


def corpo(slide, itens, topo=1.75, alt=5.15, tamanho=20, esq=0.5, larg=12.33):
    return caixa(slide, esq, topo, larg, alt, itens, tamanho, TEXTO, depois=10, prefixo="• ")


def retangulo(slide, forma, esq, topo, larg, alt, preenche, linha=None):
    s = slide.shapes.add_shape(forma, Inches(esq), Inches(topo), Inches(larg), Inches(alt))
    s.fill.solid()
    s.fill.fore_color.rgb = preenche
    if linha is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = linha
        s.line.width = Pt(1.5)
    s.shadow.inherit = False
    return s


def texto_forma(forma, txt, tamanho):
    tf = forma.text_frame
    tf.word_wrap, tf.vertical_anchor = True, MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    escreve(p, txt, tamanho, TEXTO)


def imagem(slide, chave, esq, topo, larg, alt):
    """Insere IMG/<chave>.png dentro da caixa dada, mantendo a proporção e centrando."""
    caminho = IMG / f"{chave}.png"
    with Image.open(caminho) as im:
        iw, ih = im.size
    esc = min(larg / iw, alt / ih)
    w, h = iw * esc, ih * esc
    slide.shapes.add_picture(str(caminho), Inches(esq + (larg - w) / 2), Inches(topo + (alt - h) / 2),
                             Inches(w), Inches(h))


def imagem_altura(slide, chave, esq, topo, alt):
    caminho = IMG / f"{chave}.png"
    with Image.open(caminho) as im:
        iw, ih = im.size
    slide.shapes.add_picture(str(caminho), Inches(esq), Inches(topo), Inches(iw / ih * alt), Inches(alt))


def imagem_centrada(slide, chave, topo, alt):
    caminho = IMG / f"{chave}.png"
    with Image.open(caminho) as im:
        iw, ih = im.size
    w = iw / ih * alt
    slide.shapes.add_picture(str(caminho), Inches((13.333 - w) / 2), Inches(topo), Inches(w), Inches(alt))


def titulo(slide, txt):
    caixa(slide, 0.5, 0.35, 12.33, 1.1, [txt], 28, AZUL, negrito=True, ancora=MSO_ANCHOR.BOTTOM)
    retangulo(slide, MSO_SHAPE.RECTANGLE, 0.5, 1.5, 12.33, 0.04, VERDE)


def rodape(prs, slide):
    imagem_altura(slide, "logo", 0.5, 7.0, 0.32)
    caixa(slide, 12.3, 7.0, 0.6, 0.35, [str(len(prs.slides))], 12, CINZA, alinha=PP_ALIGN.RIGHT)


def texto(prs, tit, itens, eq=None, tamanho=20):
    s = novo(prs)
    titulo(s, tit)
    corpo(s, itens, alt=3.7 if eq else 5.15, tamanho=tamanho)
    if eq:
        imagem_altura(s, eq, 0.5, 5.6, 0.8)
    rodape(prs, s)


def texto_figura(prs, tit, itens, figura, eq=None, tamanho=18):
    s = novo(prs)
    titulo(s, tit)
    corpo(s, itens, alt=3.9 if eq else 5.15, tamanho=tamanho, larg=5.9)
    imagem(s, figura, 6.6, 1.75, 6.23, 5.15)
    if eq:
        imagem_altura(s, eq, 0.5, 5.8, 0.7)
    rodape(prs, s)


def destaque(prs, tit, frase, itens):
    s = novo(prs)
    titulo(s, tit)
    caixa(s, 0.5, 1.9, 12.33, 1.4, [frase], 44, VERDE, negrito=True, alinha=PP_ALIGN.CENTER,
          ancora=MSO_ANCHOR.MIDDLE)
    corpo(s, itens, topo=3.6, alt=3.3)
    rodape(prs, s)


def fluxo(prs, tit, caixas, itens):
    s = novo(prs)
    titulo(s, tit)
    for esq, txt in zip((0.5, 4.87, 9.23), caixas, strict=True):
        texto_forma(retangulo(s, MSO_SHAPE.ROUNDED_RECTANGLE, esq, 1.9, 3.6, 1.4, FAIXA, AZUL), txt, 18)
    for esq in (4.15, 8.52):
        retangulo(s, MSO_SHAPE.RIGHT_ARROW, esq, 2.35, 0.6, 0.5, VERDE)
    corpo(s, itens, topo=3.7, alt=3.2)
    rodape(prs, s)


def duas_colunas(prs, tit, esquerda, direita, itens):
    s = novo(prs)
    titulo(s, tit)
    texto_forma(retangulo(s, MSO_SHAPE.RECTANGLE, 0.5, 1.9, 6.0, 1.6, FAIXA, AZUL), esquerda, 18)
    texto_forma(retangulo(s, MSO_SHAPE.RECTANGLE, 6.83, 1.9, 6.0, 1.6, FAIXA, VERDE), direita, 18)
    corpo(s, itens, topo=3.8, alt=3.1)
    rodape(prs, s)


def figura_itens(prs, tit, figura, itens, tamanho=18):
    s = novo(prs)
    titulo(s, tit)
    imagem(s, figura, 0.5, 1.75, 12.33, 3.6)
    corpo(s, itens, topo=5.45, alt=1.45, tamanho=tamanho)
    rodape(prs, s)


def tabela(prs, tit, cabecalho, linhas, itens=None, nota=None, tamanho=14):
    s = novo(prs)
    titulo(s, tit)
    if itens:
        corpo(s, itens, alt=1.5, tamanho=18)
    topo = 3.4 if itens else 1.85
    alt_linha = 0.4 if tamanho >= 14 else 0.3 if tamanho >= 11 else 0.27
    n = len(linhas) + 1
    graf = s.shapes.add_table(n, len(cabecalho), Inches(0.5), Inches(topo), Inches(12.33), Inches(alt_linha * n))
    tb = graf.table
    for r in tb.rows:
        r.height = Inches(alt_linha)
    for i, linha in enumerate([cabecalho, *linhas]):
        for j, valor in enumerate(linha):
            c = tb.cell(i, j)
            c.fill.solid()
            c.fill.fore_color.rgb = AZUL if i == 0 else (FAIXA if i % 2 == 1 else BRANCO)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            escreve(c.text_frame.paragraphs[0], valor, tamanho, BRANCO if i == 0 else TEXTO, negrito=i == 0)
    if nota:
        caixa(s, 0.5, topo + alt_linha * n + 0.1, 12.33, 0.4, [nota], 12, CINZA)
    rodape(prs, s)


def figura_cheia(prs, tit, figura, legenda):
    s = novo(prs)
    titulo(s, tit)
    imagem(s, figura, 0.5, 1.75, 12.33, 4.65)
    caixa(s, 0.5, 6.45, 12.33, 0.5, [legenda], 14, CINZA, alinha=PP_ALIGN.CENTER)
    rodape(prs, s)


def capa(prs):
    s = novo(prs)
    imagem_altura(s, "logo", 0.5, 0.6, 1.2)
    centro = dict(esq=0.5, larg=12.33)
    for topo, alt, txt, tam, cor, neg in [
        (2.2, 1.8, "Estimação do Ângulo de Deriva em Veículos Inteligentes utilizando Programação Genética "
                   "Multigene", 32, AZUL, True),
        (4.2, 0.5, "Alexsander Miguel do Sacramento", 22, TEXTO, False),
        (4.8, 0.5, "Orientador: Prof. Dr. Bruno Henrique Groenner Barbosa", 18, TEXTO, False),
        (5.6, 0.4, "Trabalho de Conclusão de Curso — Engenharia de Controle e Automação", 16, CINZA, False),
        (6.05, 0.4, "Universidade Federal de Lavras — Lavras, 2026", 16, CINZA, False),
    ]:
        caixa(s, centro["esq"], topo, centro["larg"], alt, [txt], tam, cor, negrito=neg, alinha=PP_ALIGN.CENTER)
    retangulo(s, MSO_SHAPE.RECTANGLE, 0, 7.25, 13.333, 0.25, VERDE)


def divisor(prs, txt):
    s = novo(prs)
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = AZUL
    caixa(s, 0.5, 3.0, 12.33, 1.5, [txt], 40, BRANCO, negrito=True, alinha=PP_ALIGN.CENTER)


def encerramento(prs):
    s = novo(prs)
    for topo, alt, txt, tam, cor, neg in [
        (2.4, 1.0, "Obrigado!", 44, AZUL, True),
        (3.6, 0.8, "Perguntas?", 28, VERDE, False),
        (4.6, 0.5, "Alexsander Miguel do Sacramento", 18, CINZA, False),
    ]:
        caixa(s, 0.5, topo, 12.33, alt, [txt], tam, cor, negrito=neg, alinha=PP_ALIGN.CENTER)
    imagem_centrada(s, "logo", 5.6, 1.0)


def abertura(prs):
    capa(prs)
    texto_figura(prs, "O ângulo de deriva mostra se o veículo ainda responde ao volante", [
        "β é o ângulo entre a velocidade do veículo e o seu eixo longitudinal.",
        "Valores altos de β indicam o limite de aderência dos pneus.",
        "Medir β exige GPS/INS ou sensores ópticos de alto custo.",
        "Por isso, β é estimado a partir dos sensores comuns do veículo.",
    ], "bicicleta", eq="eq_beta")
    texto(prs, "Os estimadores de β se dividem em três famílias", [
        "Cinemáticos: sem parâmetros do pneu, mas a integração deriva.",
        "Dinâmicos: precisos, mas dependem da rigidez do pneu e do atrito.",
        "Orientados a dados: dispensam modelo, mas costumam ser caixa-preta.",
        "O MGGP aprende dos dados e entrega equações que podem ser lidas.",
    ], eq="eq_cin")
    fluxo(prs, "Uma Iniciação Científica anterior criou um sensor virtual MGGP", [
        "5 entradas: a_x, a_y, ω_f, ω_r, ψ̇",
        "Modelo MGGP 5×2 (configuração T48)",
        "Saídas: v_x e v_y",
    ], [
        "RMSE médio de 0,2121 m/s nas velocidades (configuração T48).",
        "β pode ser calculado depois: β = atan2(v_y, v_x).",
        "Este TCC reusa a base de dados, a biblioteca e a configuração T48 da Iniciação Científica anterior do autor.",
    ])
    duas_colunas(prs, "A pergunta: vale a pena treinar β como terceira saída?",
                 "Braço 5×2: o modelo estima v_x e v_y; β = atan2(v_y, v_x)",
                 "Braço 5×3: o modelo estima v_x, v_y e β diretamente", [
                     "Q1: a terceira saída melhora β?",
                     "Q2: a terceira saída altera v_x e v_y?",
                     "Q3: no 5×3, a saída β difere do atan2 das velocidades do próprio modelo?",
                 ])
    figura_itens(prs, "No MGGP, cada saída é uma soma ponderada de árvores evoluídas", "mggp", [
        "Cada gene é uma árvore com entradas, saídas atrasadas e operadores.",
        "Os pesos dos genes saem por mínimos quadrados.",
        "As saídas estimadas realimentam todas as árvores (NARX MIMO).",
        "Operadores: +, − e ×; não há divisão.",
    ], tamanho=16)


def dados_metodo(prs):
    pistas = linhas_tex("monografia/tabelas/pistas.tex")
    refs = linhas_tex("monografia/tabelas/referencias_beta.tex")
    tabela(prs, "Os dados vêm de cinco ensaios reais de um veículo instrumentado",
           ["Pista", "Papel", "Duração [s]", "σ_β [°]"],
           [[r[0], r[1], r[3], r[5]] for r in pistas],
           itens=["Parceria com a Universidade de Jilin; 200 Hz; referência de velocidades por GPS/INS."])
    texto(prs, "O β da base é calculado, e a v_y de teste tem um deslocamento", [
        "A coluna de β bruto é o atan2 do par bruto de velocidades.",
        "Nas três pistas de teste, a v_y usada é maior por uma constante.",
        "Deslocamentos: +0,31, +0,37 e +0,31 m/s (Wang 3.1, 8.1 e 3.2).",
        "Não foi possível saber qual coluna está correta.",
        "Referência adotada: atan2 do mesmo par de velocidades usado como saída.",
    ])
    texto(prs, "Dois braços com a mesma configuração isolam o efeito da terceira saída", [
        "Configuração T48 nos dois braços: mesmos atrasos, termos e profundidade.",
        "30 treinamentos por braço, com sementes 2026 + tentativa.",
        "Três estimativas de β: A (5×2 + atan2), B (saída) e B (atan2) do 5×3.",
        "β é treinado em graus: em radianos, a aptidão quase o ignoraria.",
    ])
    texto(prs, "O plano de análise foi registrado antes dos resultados finais", [
        "Métrica: RMSE em simulação livre, por pista e por saída.",
        "Evidência principal: pistas de teste Wang 3.1, 8.1 e 3.2.",
        "Testes: Mann–Whitney (Q1, Q2) e Wilcoxon pareado (Q3), com correção de Holm.",
        "Tamanho de efeito: δ de Cliff; |δ| ≥ 0,474 é efeito grande.",
        "Plano registrado no commit bcb8e7f, em 28/10/2026.",
    ])
    tabela(prs, "Um erro de 1° em β é pequeno diante das manobras dos ensaios",
           ["Pista", "Cinemático", "5×2 + atan2", "5×3, saída 3"],
           [[r[0], r[1], r[4], r[5]] for r in refs[2:5]],
           itens=["Estimar β = 0 dá RMSE de 2,24° a 4,52° nas pistas de teste.",
                  "A 15 m/s, 1° de β equivale a cerca de 0,26 m/s de v_y.",
                  "O estimador cinemático deriva: 22,4° na pista de treino."],
           nota="RMSE de β em graus; mediana dos modelos da campanha.")


def resultados(prs):
    reav = linhas_tex("monografia/tabelas/reavaliacao.tex")
    regime = linhas_tex("monografia/tabelas/regime.tex")
    figura_itens(prs, "Em duas pistas de teste, as abordagens não diferem", "box_beta", [
        "Wang 3.1 e 8.1: diferenças de medianas abaixo de 0,1°.",
        "Os intervalos de confiança incluem o zero (cerca de −0,2° a +0,2°).",
        "Os dados não excluem diferenças dessa ordem.",
    ])
    destaque(prs, "Na Wang 3.2, o 5×3 erra menos", "1,74° → 1,10°", [
        "δ de Cliff = −0,59 (efeito grande) e p = 0,0007 após Holm.",
        "É uma única pista, a única independente da escolha da T48.",
        "Nessa pista, a v_y de referência tem o deslocamento de 0,31 m/s.",
    ])
    tabela(prs, "Com a referência corrigida, a comparação se inverte",
           ["Pista", "Variante", "RMSE ref. original", "RMSE ref. corrigida"],
           [[reav[i][j] for j in (0, 1, 2, 4)] for i in (0, 1, 3, 4, 6, 7)],
           itens=["O deslocamento de v_y foi removido, sem retreinar os modelos.",
                  "O 5×2 passa a errar menos: +0,16°, +0,45° e +0,28° (5×3 menos 5×2).",
                  "δ de Cliff ≈ +0,55 e p ≤ 0,002 após Holm; não se sabe qual referência é a correta."])
    figura_itens(prs, "A terceira saída piora v_x e custa 70% mais tempo de treino", "box_vel", [
        "v_x: de 0,16 para 0,26 m/s (Wang 8.1) e de 0,10 para 0,36 m/s (Wang 3.2); δ = 0,59 e 0,84.",
        "v_y não muda de forma significativa.",
        "Treino: 13,6 h (5×2) contra 23,1 h (5×3); reprovações: 0 de 30 (5×2) e 2 de 30 (5×3).",
    ])
    texto(prs, "No 5×3, a saída β e o atan2 das velocidades são equivalentes", [
        "Mediana das diferenças entre 0,002° e 0,017°.",
        "A saída evoluída é melhor em 89% dos modelos na Wang 3.1.",
        "A diferença é desprezível na prática.",
        "O ganho na Wang 3.2 vem de os modelos 5×3 serem diferentes, não da saída β.",
    ])
    tabela(prs, "O 5×3 erra menos em baixa velocidade, e o 5×2 em alta",
           ["Quartil de v_x", "5×2 + atan2", "5×3, saída 3"],
           [[regime[i][j] for j in (1, 2, 3)] for i in (4, 7)],
           itens=["Em baixa velocidade, o atan2 amplifica o erro de v_y: erro ≈ ε / v_x.",
                  "Quartil de menor v_x: 1,37° (5×2) contra 1,03° (5×3); no de maior v_x, 0,68° contra 0,87°.",
                  "Resultado descritivo, fora do plano de análise."])
    if INCLUIR_SOBREPOSICAO:
        figura_cheia(prs, "Os dois braços seguem as manobras, mas acumulam um desvio", "sobreposicao",
                     "Wang 3.2, modelos de RMSE mediano de cada braço; o desvio começa perto de 20 s e é maior no 5×2.")


def fechamento(prs):
    est = linhas_tex("monografia/tabelas/estrutura_beta.tex")
    tabela(prs, "As equações de β recuperam parte da estrutura cinemática",
           ["Termo", "Modelos", "Soma dos coef. (mediana [Q1; Q3])", "Cinemática"],
           [[est[i][j] for j in (0, 1, 2, 3)] for i in (0, 1, 2)],
           itens=["Todas têm persistência em β próxima de 1: um integrador com vazamento.",
                  "27 de 28 têm termo linear em a_y; o termo linear em ψ̇ aparece em só 8.",
                  "Linear com as mesmas entradas: 1,8° a 4,0°; MGGP: 0,9° a 1,7°."])
    texto(prs, "Os resultados dependem da referência; esclarecê-la é o próximo passo",
          ["Referência: a v_y de teste tem um deslocamento de cerca de 0,3 m/s.",
           "Uma base, uma configuração (T48) e três pistas de teste.",
           "Aptidão sem normalização e β em graus podem pesar contra v_x.",
           "Próximos passos: consultar quem coletou os dados, divisão protegida no MGGP e configuração T19."])
    texto(prs, "Não há evidência robusta de que a terceira saída melhore β",
          ["Q1: depende da pista e da referência; o ganho da Wang 3.2 se inverte.",
           "Q2: v_x piora, o treino custa 70% mais e há 2 reprovações.",
           "Q3: a saída β equivale ao atan2 das velocidades do mesmo modelo.",
           "Quando as velocidades também são usadas, o 5×2 com β = atan2(v_y, v_x) é preferível."])
    encerramento(prs)


def reserva(prs):
    divisor(prs, "Slides de reserva")
    tes = linhas_tex("monografia/tabelas/testes.tex")
    tabela(prs, "Testes confirmatórios nas pistas de teste",
           ["Q", "Comparação", "Pista", "Dif.", "IC95%", "Efeito", "p (Holm)"],
           [[lin[j] for j in (0, 1, 2, 4, 5, 6, 7)] for lin in tes],
           nota="Q1 e Q2: Mann–Whitney, efeito = δ de Cliff (negativo: o 5×3 erra menos). Q3: Wilcoxon pareado.",
           tamanho=11)
    texto(prs, "Como ler o intervalo interquartil, o δ de Cliff e a correção de Holm",
          ["Intervalo interquartil: de Q1 a Q3, a metade central dos modelos.",
           "δ de Cliff: P(5×3 erra mais) − P(5×3 erra menos); vai de −1 a +1.",
           "Limiares: |δ| < 0,147 desprezível; < 0,33 pequeno; < 0,474 médio; acima, grande.",
           "Com seis testes a 5%, a chance de um falso positivo chega a 26%.",
           "Holm compara o menor valor-p com 0,05/6, o seguinte com 0,05/5, e assim por diante."])
    tabela(prs, "Reavaliação completa com a referência corrigida",
           ["Pista", "Variante", "Original", "Original sem viés", "Corrigida", "Corrigida sem viés"],
           linhas_tex("monografia/tabelas/reavaliacao.tex"),
           nota="Deslocamentos removidos: 0,31 m/s (Wang 3.1), 0,37 m/s (Wang 8.1) e 0,31 m/s (Wang 3.2).")
    tabela(prs, "A linha de base linear erra mais que o MGGP em todas as pistas",
           ["Pista", "Linear 5×2 + atan2", "Linear 5×3, saída 3", "MGGP 5×2 + atan2", "MGGP 5×3, saída 3"],
           linhas_tex("monografia/tabelas/linear.tex"),
           nota="A versão linear com realimentação das saídas divergiu em simulação livre.")
    texto(prs, "A aproximação β ≈ v_y / v_x erra no máximo 0,8° nestes ensaios",
          ["Até cerca de 10°, v_y / v_x = tan β difere de β em cerca de 1% ou menos.",
           "Nos ensaios, |β| passa de 10° em até 6,8% das amostras e chega a 19,7°.",
           "Referência e estimativas usam sempre o atan2 exato."])
    tabela(prs, "Parâmetros do MGGP e do protocolo de treinamento",
           ["Parâmetro", "Valor"],
           linhas_tex("monografia/tabelas/parametros.tex"),
           tamanho=12)
    tabela(prs, "Erro de β por quartil de |β| e de v_x",
           ["Eixo", "Quartil", "5×2 + atan2", "5×3, saída 3", "5×3 + atan2"],
           linhas_tex("monografia/tabelas/regime.tex"),
           nota="Quartis de cada pista; resultados descritivos.")


BLOCOS = [abertura, dados_metodo, resultados, fechamento, reserva]


def linhas_tex(caminho):
    """Linhas de dados de uma tabela .tex (entre midrule e bottomrule), com as células já em texto simples."""
    tex = Path(caminho).read_text(encoding="utf-8")
    corpo_tex = tex.split(r"\midrule", 1)[1].split(r"\bottomrule", 1)[0]
    linhas = []
    for linha in corpo_tex.split("\\\\"):
        if not linha.strip():
            continue
        celulas = []
        for cel in linha.split("&"):
            cel = cel.strip()
            for de, para in LATEX:
                cel = cel.replace(de, para)
            celulas.append(cel)
        linhas.append(celulas)
    return linhas


def verifica(prs):
    """Todo número decimal de TEXTOS deve ocorrer nas fontes da monografia."""
    for bloco in BLOCOS:
        bloco(prs)
    fontes = [ROOT / "monografia" / "main.tex", *sorted((ROOT / "monografia" / "secoes").glob("*.tex")),
              *sorted((ROOT / "monografia" / "tabelas").glob("*.tex"))]
    base = "\n".join(f.read_text(encoding="utf-8") for f in fontes).replace("{,}", ",")
    tokens = [(t, txt) for txt in TEXTOS for t in re.findall(r"\d+,\d+", txt)]
    faltam = [(t, txt) for t, txt in tokens if t not in base]
    for t, txt in faltam:
        print(f"AUSENTE: {t} | {txt}")
    if faltam:
        sys.exit(1)
    print(f"OK: {len(tokens)} números conferidos")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--saida", default=str(SAIDA))
    ap.add_argument("--somente-figuras", action="store_true", help="só rasteriza figuras e equações")
    ap.add_argument("--teste-tabela", metavar="PATH", help="imprime as linhas parseadas de uma tabela .tex")
    ap.add_argument("--verificar", action="store_true", help="confere os números dos slides contra a monografia")
    args = ap.parse_args()
    if args.teste_tabela:
        linhas = linhas_tex(args.teste_tabela)
        print(f"{len(linhas)} linhas")
        print(" | ".join(linhas[0]))
        return
    if args.verificar:
        prs = Presentation()
        prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
        verifica(prs)
        return
    rasteriza()
    if args.somente_figuras:
        return
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    for bloco in BLOCOS:
        bloco(prs)
    saida = Path(args.saida)
    saida.parent.mkdir(parents=True, exist_ok=True)
    prs.save(saida)
    print(f"{saida}: {len(prs.slides)} slides")


if __name__ == "__main__":
    main()
