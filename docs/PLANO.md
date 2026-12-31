# Plano

## Decisões

- **Rust no host, CUDA C++ nos kernels de GPU.** O tempo é gasto nos kernels; o Rust traz segurança e simplicidade
  ao resto (CLI, servidor, cache de experts, kernels de CPU).
- **CUDA antes de Vulkan.** Em Pascal, os números públicos do llama.cpp dão ao CUDA cerca do dobro do prefill do
  Vulkan. Pascal exige CUDA 12.x, porque o CUDA 13 não compila para ele.
- **Piso SSE4.2.** O build usa `x86-64-v2`. AVX2 e AVX-512 só entram por detecção em tempo de execução (`fl-cpu`).
- **Escopo:** Qwen4-35B-A3B e Qwen3.8-Flash-Next, CLI, APIs OpenAI e Anthropic, cache de conversa e drafting.
- **Código de terceiros:** só de projetos com licença compatível e com crédito. O `llm.asm` (MITNC-1.0) não é usado.

## Fases

| Fase | Entrega | Pronto quando |
| --- | --- | --- |
| 0 | GGUF, configuração, tokenizer, CLI | os ids são iguais aos da Hugging Face e os arquivos reais abrem |
| 1 | Qwen4 na CPU com SSE4.2, simples e correto | os logits batem com uma referência independente |
| 2 | Qwen4 em CUDA, com cache de experts | os logits batem com a Fase 1; ver a meta abaixo |
| 3 | servidor OpenAI/Anthropic, ferramentas, cache de conversa | Claude Code e OpenCode completam uma tarefa |
| 4 | Flash-Next com experts na RAM e drafting | ver a meta abaixo |
| 5 | otimização | cada mudança tem um A/B/B/A que a justifica |

## Meta

Medidas do Strata na mesma máquina, publicadas no fork
[Strata-avx-sse4.2](https://github.com/almirjakubaitis/Strata-avx-sse4.2) (branches `bench/qwen4-p6000-sse42` e
`p6000-bench`):

| Modelo | Prompt 4K / 16K (tok/s) | Geração no chat (tok/s) |
| --- | ---: | ---: |
| Qwen4-35B-A3B UD-IQ4_XS (GPU limitada a 190 W) | 814 / 824 | 73 |
| Qwen3.8-Flash-Next Q2_0, kernels MMQ (250 W) | 429–440 / 478–485 | ~39 |

Se a Fase 2 terminar longe do primeiro resultado, o projeto para e é reavaliado.

## Conferido na Fase 0

- Os GGUF publicados `unsloth/Qwen4-35B-A3B-GGUF` UD-IQ4_XS e `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF` IQ2_XS
  abrem, e suas dimensões passam nas conferências de `fl-model`. Só os cabeçalhos foram lidos, não os pesos.
- Com o vocabulário desses arquivos, os ids são iguais aos do `tokenizer.json` oficial de cada modelo.
- O Flash-Next normaliza o texto em NFC (`pre = qwen35`); o Qwen4, não (`pre = qwen4`).
- No Qwen4, marcadores escritos por usuários (`<think>`) são texto comum. O servidor da Fase 3 deve codificar o
  conteúdo das mensagens com `Markers::AsText`, e não o prompt inteiro já montado.

## Hipóteses a medir

- Projeções densas do prompt em INT8 (`dp4a`) no lugar de FP32.
- Cada expert dividido entre os dois nós NUMA, com a memória posta no nó que vai lê-la.
