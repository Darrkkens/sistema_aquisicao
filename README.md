# Sistema de Aquisicao Acustica

Sistema basico em Python para adquirir sinais acusticos ambientais, aplicar condicionamento digital simples, armazenar dados e gerar graficos para analise.

## Arquitetura

1. Microfone ou sensor acustico USB/P2 conectado ao computador.
2. Aquisicao pelo Python usando `sounddevice` ou, no WSL, `soundcard` com PulseAudio/WSLg.
3. Condicionamento digital com ganho e filtro passa-altas.
4. Armazenamento em arquivo WAV e metadados JSON.
5. Processamento com RMS, pico, dBFS e taxa de cruzamento por zero.
6. Visualizacao com `matplotlib`.

## Instalacao

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

No Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Uso com microfone

Primeiro liste os dispositivos de entrada:

```bash
python sistema_aquisicao_acustica.py --listar-dispositivos
```

Depois use o indice do microfone correto:

```bash
python sistema_aquisicao_acustica.py --taxa 44100 --canais 1 --dispositivo 0
```

No WSL, use o backend PulseAudio se a listagem mostrar `RDP Source`:

```bash
python sistema_aquisicao_acustica.py --backend soundcard --listar-dispositivos
python sistema_aquisicao_acustica.py --backend soundcard --monitorar --duracao 10 --dispositivo 0
python sistema_aquisicao_acustica.py --backend soundcard --dispositivo 0 --ganho 0.5
```

Por padrao, a captura dura 1 hora e gera 2 arquivos WAV de 30 minutos.

Para capturar 8 horas:

```bash
python sistema_aquisicao_acustica.py --backend soundcard --horas 8 --dispositivo 0 --ganho 0.5
```

## Teste sem microfone

```bash
python sistema_aquisicao_acustica.py --simular --duracao 3
```

O modo `--simular` nao capta o microfone. Ele gera um sinal sintetico apenas para testar o processamento e a geracao dos arquivos.

## Parametros uteis

- `--duracao`: tempo total de aquisicao em segundos. Padrao: 3600.
- `--horas`: tempo total de aquisicao em horas.
- `--segmento-minutos`: duracao de cada arquivo WAV. Padrao: 30.
- `--taxa`: taxa de amostragem em Hz.
- `--canais`: numero de canais do microfone.
- `--ganho`: ganho digital aplicado ao sinal.
- `--passa-altas`: frequencia do filtro passa-altas em Hz.
- `--saida`: pasta onde os resultados serao salvos.
- `--listar-dispositivos`: mostra as entradas de audio detectadas.
- `--dispositivo`: escolhe o microfone pelo indice ou nome.
- `--backend`: escolhe `auto`, `sounddevice` ou `soundcard`.
- `--monitorar`: mostra o nivel do microfone em dBFS sem salvar arquivos.
- `--simular`: gera sinal sintetico para testar sem microfone.

## Problema: sai apenas um "piii"

Se voce esta ouvindo apenas um apito, tom continuo ou audio vazio:

- Confira se nao esta usando `--simular`, pois esse modo nao usa microfone.
- Rode `python sistema_aquisicao_acustica.py --listar-dispositivos`.
- Escolha uma entrada real de microfone com `--dispositivo`.
- No WSL, tente `--backend soundcard`, pois o microfone costuma aparecer como `RDP Source`.
- Teste com `--monitorar` e fale perto do microfone. O nivel deve subir claramente.
- Se o medidor ficar perto de `-90 dBFS`, o arquivo sera salvo, mas praticamente sem som.
- Reduza o ganho com `--ganho 0.5`.
- Use fone de ouvido para evitar realimentacao entre caixa de som e microfone.
- Se estiver no WSL e nenhum microfone aparecer, execute o projeto no Python do Windows ou configure a entrada de audio do WSLg/PulseAudio.

Se o medidor ficar perto de `-90 dBFS` mesmo com voce falando, o WSL esta recebendo uma fonte muda. Nesse caso, ajuste no Windows:

1. Abra Configuracoes > Privacidade e seguranca > Microfone.
2. Ative o acesso ao microfone.
3. Ative o acesso para aplicativos da area de trabalho.
4. Em Configuracoes > Sistema > Som > Entrada, selecione o microfone correto.
5. Fale no microfone e confirme se a barra de entrada do Windows se mexe.
6. Se usa Voicemeeter, selecione o microfone fisico como entrada padrao ou configure o roteamento corretamente.
7. Rode `wsl --shutdown` no PowerShell.
8. Abra o WSL novamente e repita o teste com `--monitorar`.

Se quiser usar especificamente o backend `sounddevice` no WSL, tambem pode ser necessario instalar a biblioteca do PortAudio:

```bash
sudo apt update
sudo apt install libportaudio2
```

## Saida gerada

Cada execucao cria uma pasta dentro de `dados/` com:

- `audio_001.wav`, `audio_002.wav`, etc.: audios de 30 minutos.
- `analise_001.png`, `analise_002.png`, etc.: forma de onda de cada audio.
- `metadados.json`: configuracao, metricas e caminhos de todos os segmentos.

## Observacoes de hardware

Para um prototipo de laboratorio, um microfone USB ja permite validar a cadeia de aquisicao. Para medicoes mais rigorosas, use microfone calibrado, pre-amplificador adequado, isolamento contra ruido eletrico e procedimento de calibracao para converter dBFS em dB SPL.
