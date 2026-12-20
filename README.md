# WorkflowVideos — Estúdio Local em 2 Fluxos com IA

Pipeline **100% local e privado** (Windows 10 + GPU NVIDIA ou CPU) para curadoria de vídeos longos em **2 fluxos desacoplados**:

1. **Fluxo 1 — Análise e Curadoria (`A / B / C`):**
   - Extrai sinais de **onda de áudio** (energia RMS, picos/impactos, fala, silêncios) e **imagem** (cortes de cena, nitidez/desfoque, movimento, exposição, cor e rostos).
   - Identifica automaticamente ou permite escolher o **estilo do vídeo**: `Automático`, `Viagem`, `Vlog`, `Gameplay` ou `Esportes/Ação`.
   - Gera **thumbnails**, **contact sheets** e **timestamps** classificados em **`A`**, **`B`** e **`C`**.
   - **Cache inteligente (`signals.json`):** você pode re-rodar o Fluxo 1 várias vezes (trocando estilo, critérios ou ativando IA local via Ollama) sem reprocessar o vídeo bruto.
2. **Fluxo 2 — Corte, Legendas e Montagem (FFmpeg + NVENC):**
   - A partir dos trechos selecionados e ordenados (com *drag & drop*) na interface web, corta apenas o necessário do vídeo original em alta qualidade.
   - Exporta como **videoclipe único** (corte seco ou *crossfade* suave de vídeo+áudio), **vários mini-vídeos separados**, ou **vídeo inteiro original** (sem cortes, ideal para aplicar apenas legendas).
   - Aplica **legendas sincronizadas automaticamente** com os cortes (*Hardsub* queimado no vídeo ou *Softsub* selecionável + `.srt`).
   - Usa aceleração **GPU NVIDIA (`h264_nvenc`)** automaticamente quando disponível (ex.: RTX 3060 Ti), além de suportar cópia direta ultrarrápida (`-c copy`) e exportação de timeline **`.edl`** (DaVinci Resolve / Premiere).
3. **Transcrição Local (Whisper) & Gerenciador de VRAM:**
   - Gera transcrição local com `faster-whisper` em subprocesso isolado com watchdog de segurança e fallback automático para CPU (padrão **Português**, modo **Automático** e outros idiomas), com editor de texto e download `.srt`.
   - Botão **VRAM / Modelos** no topo da interface mostra o uso de VRAM da GPU (`nvidia-smi`), modelos ativos no **Ollama** e no **Whisper**, permitindo descarregar individualmente ou **liberar toda a VRAM** em 1 clique.
4. **Etapa 5 — Trilha Sonora (Música sem Copyright + Fade In / Fade Out):**
   - Sugestões integradas de músicas royalty-free (Kevin MacLeod / Incompetech CC BY 4.0) priorizadas automaticamente pelo estilo detectado do vídeo, com player de preview embutido.
   - Busca direta em repositórios gratuitos sem chave de API (**Incompetech** e **Internet Archive CC0/Creative Commons**), links rápidos (YouTube Audio Library, Pixabay Music, Mixkit), download por URL direta e adição manual de músicas do seu PC (upload ou leitura direta do disco sem copiar).
   - Mixagem ultrarrápida sem re-encodar o vídeo (`-c:v copy -c:s copy`) com controles de **Fade In**, **Fade Out**, mistura (fundo musical) ou substituição do áudio, volumes independentes, ponto de início da música e loop automático.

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

1. Execute **`setup_windows.bat`** (cria/atualiza a `.venv` e instala todas as dependências, incluindo `faster-whisper`).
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
4. **Legendas (opcional):** na aba **Legendas**, escolha o idioma (**Português** por padrão ou **Automático**), gere a transcrição, revise o texto se quiser e clique em **Usar no Fluxo 2**.
5. **Rodar Fluxo 2:** na aba **Fluxo 2 · Montar**, arraste para reordenar os trechos selecionados, escolha **Videoclipe único**, **Vários mini-vídeos** ou **Vídeo inteiro original**, selecione o modo de legenda (*Queimar no vídeo* ou *Selecionável + .SRT*) e clique em **Gerar Vídeo**.
6. **Etapa 5 · Trilha Sonora (opcional):** escolha uma trilha sem copyright sugerida, busque nos repositórios online, cole uma URL ou carregue uma música do PC; ajuste volumes, **Fade In** e **Fade Out**, e aplique ao vídeo gerado no Fluxo 2 (ou ao vídeo original).
7. **Liberar VRAM:** clique em **VRAM / Modelos** no canto superior direito para ver a memória usada na RTX 3060 Ti e descarregar modelos do Ollama ou Whisper.

---

## Estrutura gerada em `workspace/`

```text
workspace/
├── music/                    # Biblioteca local de músicas baixadas/enviadas e library.json
└── projects/
    └── <nome_do_projeto>/
        ├── project.json      # Metadados do vídeo e histórico de exportações
        ├── signals.json      # Cache dos sinais de áudio + imagem (evita retrabalho)
        ├── analysis.json     # Trechos, timestamps, notas A/B/C e justificativas
        ├── transcript.json   # Transcrição e timestamps editáveis (Whisper)
        ├── transcript.srt    # Legenda completa em formato SRT
        ├── selection.json    # Lista ordenada de trechos escolhidos para o Fluxo 2
        ├── thumbs/           # Thumbnails e contact sheets (reutilizados por cache)
        └── exports/          # Vídeos montados, mini-vídeos, vídeos com trilha, .srt, .edl e manifestos
```

---

## Rodando testes automatizados

```bash
pytest -v
```