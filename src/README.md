# Calibração de câmeras

O código está organizado por domínio. Os cálculos ficam separados das interfaces;
utilitários usados por mais de um domínio ficam em `common/`.

| Pasta | Responsabilidade |
| --- | --- |
| `calibration/` | Calibração geométrica, padrões, extrínsecos e exportação YAML |
| `stereo_color/` | Calibração de cor, imagens RAW, detecção da carta e processamento |
| `disparity/` | Retificação, cálculo e avaliação da disparidade |
| `diagnostics/` | Scripts e gráficos para inspeção de imagens e geometria |
| `common/` | Leitura YAML, transformações rígidas, imagens e widgets Qt compartilhados |
| `tests/` | Testes de regressão sem câmera conectada |

### Interface de calibração geométrica

- `state.py`: dados, associação das detecções e retificação, sem dependência de Qt.
- `workers.py`: detecção e calibração executadas em segundo plano.
- `review_tab.py`: seleção de imagens e revisão das detecções.
- `result_tabs.py`: resultados, prévia da retificação e exportação.
- `analysis_tabs.py`: distorção, histogramas, CLAHE e extrínsecos em 3D.
- `stereo_calib_gui.py`: composição das abas e inicialização da janela.

Os nomes públicos dos pacotes continuam disponíveis. Importar os pacotes e os
módulos numéricos de disparidade, cor e distorção não inicializa a interface nem
seleciona um backend gráfico global.

## Executar

Na raiz de `camera-calibration`, com as dependências do projeto instaladas:

```bash
# Visualizador de cor e processamento
PYTHONPATH= .venv/bin/python -m src.color_calibration_gui

# Calibração geométrica estéreo
PYTHONPATH= .venv/bin/python -m src.calibration.stereo_calib_gui

# Ajuste de disparidade
PYTHONPATH= .venv/bin/python -m src.disparity.disparity_gui
```

Execute os módulos com `python -m` na raiz do projeto para resolver os imports
relativos. O lançador `src/color_calibration_gui.py` também aceita execução direta.

O prefixo `PYTHONPATH=` evita carregar pacotes de ambientes externos (por exemplo,
ROS ou ArduPilot). A combinação fixada é NumPy 1.26.4, SciPy 1.14.1 e
OpenCV contrib 4.10.0.84; instale apenas a distribuição contrib do OpenCV para
evitar sobreposição de arquivos `cv2`.

## Verificação e manutenção

A partir de `src/`:

```bash
PYTHONPATH=.. MPLBACKEND=Agg ../.venv/bin/python -m unittest discover -s tests -v
python -m black --check .
python -m pyflakes .
```

Black e Pyflakes são ferramentas opcionais de desenvolvimento. A configuração de
formatação fica em `pyproject.toml`. Os testes usam `unittest`, NumPy, OpenCV e as
dependências gráficas do projeto; as janelas Qt são verificadas em modo `offscreen`.
Não é necessário conectar câmeras. Acesso a hardware e validação visual com capturas
reais devem ser realizados no ambiente de aquisição.

Para novas alterações, mantenha os cálculos nos módulos de domínio, use as funções
de `common/` em vez de duplicá-las e deixe as interfaces responsáveis pela interação.

## Fluxo de calibração de cores

Na raiz de `camera-calibration`, execute:

```bash
PYTHONPATH= .venv/bin/python -m src.color_calibration_gui
```

A janela abre na comparação **Original / resultado**. Em **Arquivos**, selecione uma imagem ou um par. Em **Processamento**, ative WB, CCM, sombras e CLAHE e ajuste a redução de ruído e a saturação. Use **Ver etapas intermediárias** para inspecionar cada etapa.

- **Calibrar WB e CCM** abre o editor da carta Macbeth e exporta a calibração de cor por câmera. Selecione os YAMLs exportados em Arquivos.
- **Calibrar sombras** usa uma coleta estéreo Bayer12p. Abra um RAW de referência e marque a carta, a região lisa e a região de detalhe nas duas câmeras, ou importe as regiões do laboratório. Após exportar, abra o `processing.json` na janela principal. O visualizador carrega também o `shadow_preview.yaml` da mesma pasta.
- **Exportar resultado** salva as imagens processadas em resolução nativa.
