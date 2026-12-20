# WorkflowVideos — Estúdio Local em 2 Fluxos com IA

Pipeline **100% local e privado** (Windows 10 + GPU NVIDIA ou CPU) para curadoria de vídeos longos em **2 fluxos desacoplados**:

1. **Fluxo 1 — Análise e Curadoria (`A / B / C`):**
   - Extrai sinais de **onda de áudio** (energia RMS, picos/impactos, fala, silêncios) e **imagem** (cortes de cena, nitidez/desfoque, movimento, exposição, cor e rostos).
   - Identifica automaticamente ou permite escolher o **estilo do vídeo**: `Automático`, `Viagem`, `Vlog`, `Gameplay` ou `Esportes/Ação`.
   - Gera **thumbnails**, **contact sheets** e **timestamps** classificados em **`A`**, **`B`** e **`C`**.
   - **Cache inteligente (`signals.json`):** você pode re-rodar o Fluxo 1 várias vezes (trocando estilo, critérios ou ativando IA local via Ollama) sem reprocessar o vídeo bruto.
2. **Fluxo 2 — Corte e Montagem (FFmpeg + NVENC):**
   - A partir dos trechos selecionados e ordenados na interface web, corta apenas o necessário do vídeo original em alta qualidade.
   - Exporta como **videoclipe único** (corte seco ou *crossfade* suave de vídeo+áudio) **ou** **vários mini-vídeos separados**.
   - Usa aceleração **GPU NVIDIA (`h264_nvenc`)** automaticamente quando disponível (ex.: RTX 3060 Ti), além de suportar cópia direta ultrarrápida (`-c copy`) e exportação de timeline **`.edl`** (DaVinci Resolve / Premiere).

---

## Requisitos (Windows 10)

- **Python 3.10+** — [python.org](https://www.python.org/downloads/) *(marque "Add Python to PATH")*
- **FFmpeg** no PATH — no PowerShell do Windows 10:
  ```powershell
  winget install Gyan.FFmpeg
  ```
- **Ollama (opcional — para IA Local com Visão na RTX 3060 Ti):**
  1. Instale em [ollama.com/download/windows](https://ollama.com/download/windows)
  2. Baixe um modelo de visão que roda folgado em **8GB de VRAM**:
     ```powershell
     ollama pull qwen2.5vl:7b
     ```
     *(Alternativas ainda mais rápidas: `qwen2.5vl:3b` ou `gemma3:4b`.)*

---

## Instalação e Execução (Windows 10)

1. Execute **`setup_windows.bat`** (cria a `.venv` e instala todas as dependências).
2. Execute **`run_windows.bat`** — o servidor local sobe e abre automaticamente **`http://127.0.0.1:8000`** no navegador.

> **Linux / macOS:**
> ```bash
> python3 -m venv .venv
> source .venv/bin/activate
> pip install -r requirements.txt
> python run.py
> ```

---

## Como usar

1. **Carregar vídeo (sem copiar gigabytes):** clique em **+ Novo vídeo** e navegue pelas pastas/discos do PC (`C:\`, `D:\`, `Vídeos`) para apontar direto para o arquivo original.
2. **Rodar Fluxo 1:** escolha o estilo (ou deixe em **Automático**), selecione **Modo Rápido** ou **IA Local (Ollama Vision)** e clique em **Executar Fluxo 1**.
3. **Curadoria `A / B / C`:**
   - Veja a **onda de áudio** colorida pelas notas e clique em qualquer ponto para dar preview exato do trecho no player.
   - Passe o mouse nas thumbnails para ver início/meio/fim de cada trecho.
   - Filtre por `Só A` ou `A + B`, ajuste notas ou timestamps (`in/out`) manualmente e marque os trechos que vão para a montagem.
4. **Rodar Fluxo 2:** na aba **Fluxo 2 · Montar**, reordene os trechos selecionados, escolha **Videoclipe único** ou **Vários mini-vídeos**, e clique em **Gerar Vídeo**.

---

## Estrutura gerada em `workspace/`

```text
workspace/
└── projects/
    └── <nome_do_projeto>/
        ├── project.json      # Metadados do vídeo e histórico de exportações
        ├── signals.json      # Cache dos sinais de áudio + imagem (evita retrabalho)
        ├── analysis.json     # Trechos, timestamps, notas A/B/C e justificativas
        ├── selection.json    # Lista ordenada de trechos escolhidos para o Fluxo 2
        ├── thumbs/           # Thumbnails e contact sheets (reutilizados por cache)
        └── exports/          # Vídeos montados, mini-vídeos, .edl e export_manifest.json
```

---

## Rodando testes automatizados

```bash
pytest -v
```