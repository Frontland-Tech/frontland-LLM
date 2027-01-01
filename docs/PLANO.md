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

## Conferido na Fase 1

- **Implementação oficial.** Num Qwen4 minúsculo e aleatório, os logits diferem dos do `transformers` 5.27.1 em
  0,0001 no máximo. O código oficial em `f32` difere de si mesmo em `f64` pelo mesmo tanto.
- **Modelo real.** Com o UD-IQ4_XS, 83 de 83 escolhas são iguais às do llama.cpp, e nenhum logit difere mais que
  0,00003. Para isso o llama.cpp foi alterado para multiplicar pesos decodificados por ativações `f32`.
- **Atenção esparsa.** O mesmo vale para 200 tokens com o limite do seletor reduzido de 2.048 para 64.
- **Ruído do llama.cpp.** Sem a alteração, ele quantiza as ativações em 8 bits e troca 6% das escolhas (KL 0,03). A
  perda média em texto não piora. Kernels inteiros na GPU devem ser julgados contra essa medida.
- **Repetível.** O resultado tem os mesmos bits com SSE4.2 ou AVX2 e com qualquer divisão do prompt.

Para conferir outra máquina com os pesos reais, veja `crates/fl-engine/tests/real.rs`.

## Fase 3, adiantada

A Fase 2 precisa da P6000, então o servidor foi feito antes, sobre o motor de processador. Ele fala com o motor só pelo
trait `Backend` (`crates/fl-server/src/lib.rs`), que é o que a GPU terá de implementar.

- **Cache de conversa.** O estado do DeltaNet (63 MB no Qwen4) não volta atrás; o da atenção (41 KB por token, em
  `f32`) só cresce e pode ser cortado. Por isso cada conversa guarda até seis cópias do primeiro: no fim das
  instruções, no começo da última mensagem do usuário e no fim de cada prompt.
- **Claude Code.** A primeira linha do seu prompt de sistema muda a cada pedido (`x-anthropic-billing-header`). Ela é
  descartada, ou nada do prompt seria reaproveitado.
- **Pedidos paralelos.** Quando falta memória, saem primeiro as conversas curtas antigas (menos de 4.096 tokens) e
  depois as longas antigas. A longa usada por último só sai para dar lugar a outra longa.
- **Pouca RAM.** Os experts escolhidos são pedidos ao disco antes da conta. Com o arquivo fora da memória, isso levou a
  leitura de 0,9 para 3,3 tok/s e a geração de 0,65 para 2,0 tok/s (43 e 12 tokens, uma medida de cada).

Conferido:

- As conversas são montadas exatamente como no codificador oficial do Qwen4 (`tools/chat_golden.py`).
- Claude Code 2.1.358 e OpenCode 1.19.6 corrigiram um erro num arquivo com o Qwen4 real: leram, editaram e
  explicaram. Para caber no tempo do processador, os dois rodaram só com as ferramentas de ler e editar, um prompt de
  sistema curto e sem raciocínio. **Falta** repetir com a configuração completa, o que só é prático na GPU.
- Todos os testes passam com o processador emulado pelo QEMU como Westmere (SSE4.2, sem AVX), a geração do X5670. O
  processador real ainda não foi testado: `tools/check.sh`.

## Fase 4, a parte do processador

O Flash-Next usa a mesma conta que o Qwen4, com outras dimensões. Faltavam os formatos de peso e o de conversa.

- **Formatos.** Os 13 tipos que faltavam (de `IQ1_S` a `Q5_1`) decodificam como no ggml. Eles cobrem os
  tipos vistos nas versões da ISTA DASLab, da Unsloth e da ggml-org, menos a NVFP4. Só a IQ2_XS da ISTA foi executada.
- **Modelo real.** Com o IQ2_XS da ISTA DASLab, 112 de 112 escolhas são iguais às do llama.cpp exato. Num texto de 27
  tokens nenhum logit difere mais que 0,00002. Num de 85 a diferença chega a 0,34 a partir do token 33: ali dois
  experts da camada 20 disputam a última vaga com probabilidades a 7 partes em 10 milhões uma da outra, e cada engine
  fica com um. Forçando a mesma escolha, a diferença volta a 0,00002. A Fase 2 tem de comparar levando isso em conta.
- **Conversa.** O texto é igual ao do template do modelo (`tools/chat_golden.py`). Ao contrário do Qwen4, ele é
  tokenizado inteiro: um ponto e a quebra de linha que o segue são um token só. Marcadores escritos numa mensagem
  continuam sendo texto, o que o template não garante.
- **Servidor.** Com o modelo real ele chamou uma ferramenta e respondeu a partir do resultado, e o segundo pedido
  reaproveitou os 306 tokens do primeiro. Faltam o Claude Code e o OpenCode, lentos demais no processador.
- **Tamanhos no IQ2_XS.** Os experts somam 35,5 GB, cada um tem 1,4 MB, e um token usa 480 deles: 0,7 GB. O resto do
  modelo tem 3,8 GB. A tabela de n-gramas tem 28,8 GB, dos quais um token lê 16 linhas.
- **Falta** o drafting (MTP), que não vem nesses arquivos e só dá para avaliar com a velocidade da GPU.

## Hipóteses a medir

- Projeções densas do prompt em INT8 (`dp4a`) no lugar de FP32. **Só entra se passar na comparação com o motor de
  processador**, também com contexto longo. O Strata desligou uma opção assim no Qwen4 em placas RTX 40 (commit
  `9b23460e9`): a escolha mais provável só coincidia em 90% dos casos (KL média 0,033) na RTX 4090 e em 95% na 4060,
  por 4 a 8% de velocidade no prompt. Em placas sm_86 a mesma opção prejudicou a busca em 128 mil tokens. Na P6000,
  sem Tensor Cores, o ganho pode ser maior; o risco é o mesmo.
- Cada expert dividido entre os dois nós NUMA, com a memória posta no nó que vai lê-la.

## Strata, da v0.2.47 à v0.2.49

Comparado em 01/01/2027, até o commit `3a78c82f1`, lendo o código sem executá-lo. Nada acelera o Qwen4 em Pascal, então
a meta da Fase 2 não muda.

- **Aplicado aqui:** `seed: -1` sorteia uma semente, pedidos comprimidos são aceitos e pedidos curtos não tiram a
  conversa longa do cache.
- **Para a Fase 2:** kernels `dp4a` para sm_61 feitos para outros modelos, em
  `engine/src/glimmer/glimmer_pascal_sm61.cuh` e `engine/src/inkling2/cuda/ink_pascal_sm61.cuh` (MIT).
- **Para a Fase 5:** restringir os tokens para que o JSON e as chamadas de ferramenta saiam sempre válidos
  (`70e3fb2c9`, com `llguidance`).
