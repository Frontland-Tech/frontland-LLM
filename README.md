# Frontland LLM

Engine em Rust para rodar modelos de IA localmente, só por linha de comando. O alvo inicial é um par de
Xeon X5670 (SSE4.2, sem AVX) com uma Quadro P6000 (Pascal, `sm_61`), e os modelos Qwen4-35B-A3B e
Qwen3.8-Flash-Next.

**Estado:** roda os dois modelos inteiros no processador, de forma exata e lenta: é a referência para os kernels de
GPU, que ainda não existem. O servidor com as APIs da OpenAI e da Anthropic já funciona sobre ele. O
formato NVFP4 do Flash-Next não é lido.
O caminho até lá está em [docs/PLANO.md](docs/PLANO.md).

## Compilar

Precisa de Rust 1.90 ou mais novo. O binário roda em qualquer x86-64 com SSE4.2.

```sh
cargo build --release
```

## Usar

```sh
target/release/frontland run modelo-00001-of-00002.gguf "Por que o céu é azul?"
target/release/frontland serve modelo-00001-of-00002.gguf
target/release/frontland doctor
target/release/frontland inspect modelo-00001-of-00002.gguf
target/release/frontland tokenize modelo-00001-of-00002.gguf "Olá, mundo" --pieces
```

## Servidor

`frontland serve` atende em `http://127.0.0.1:8080`. As opções estão em `frontland serve --help`. Para aceitar outros
computadores (`--host 0.0.0.0`) ele exige uma chave, em `--api-key` ou na variável `FRONTLAND_API_KEY`.

| Caminho | API |
| --- | --- |
| `POST /v1/chat/completions` | OpenAI: conversa, com ferramentas e raciocínio |
| `POST /v1/completions` | OpenAI: continua um texto puro |
| `POST /v1/messages`, `/v1/messages/count_tokens` | Anthropic |
| `GET /v1/models`, `/health` | lista de modelos e estado |

Claude Code:

```sh
export ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_AUTH_TOKEN=local
export ANTHROPIC_MODEL=qwen4 ANTHROPIC_DEFAULT_HAIKU_MODEL=qwen4
export CLAUDE_CODE_AUTO_COMPACT_WINDOW=131072 API_TIMEOUT_MS=3000000 CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1
claude
```

OpenCode, em `opencode.json`:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "model": "frontland/qwen4",
  "provider": {
    "frontland": {
      "npm": "@ai-sdk/openai-compatible",
      "options": { "baseURL": "http://127.0.0.1:8080/v1", "apiKey": "local" },
      "models": { "qwen4": { "name": "Qwen4", "limit": { "context": 131072, "output": 32000 } } }
    }
  }
}
```

O que saber:

- Os pedidos são atendidos um de cada vez, na ordem de chegada. Um pedido cujo cliente foi embora é abandonado.
- Cada pedido lê só a parte do prompt que ainda não foi lida. `--cache-mib` limita a memória das conversas guardadas.
- O corpo de um pedido pode vir comprimido (`gzip`, `deflate` ou `zstd`), com até 64 MiB depois de aberto.
- `response_format` e `output_config` com JSON viram uma instrução ao modelo, sem garantia de que ele a siga.
- Imagens, `logprobs`, mais de uma resposta por pedido e a API Responses não são aceitos.

## Testar

```sh
cargo test --workspace
```

`tools/check.sh QWEN4.gguf [FLASH-NEXT.gguf]` confere um computador novo: compila, roda os testes, compara os modelos
reais com a referência e mede a velocidade.

Os arquivos de referência dos testes vêm de fora deste projeto, pelos scripts em `tools/`: ids da biblioteca
`tokenizers`, pesos decodificados pelo `gguf`, logits da implementação oficial do Qwen4 no `transformers` e conversas
montadas pelo código oficial de cada modelo. `tools/llama-exact` monta um llama.cpp que faz as contas sem arredondar as
ativações, para conferir modelos inteiros.

## Código

| Pasta | O que faz |
| --- | --- |
| `crates/fl-gguf` | arquivos GGUF: metadados, tensores sem cópia, modelos divididos |
| `crates/fl-model` | dimensões da arquitetura `qwen4exp`, lidas e conferidas |
| `crates/fl-tokenizer` | tokenizer Qwen e decodificação em fluxo |
| `crates/fl-tensor` | pesos quantizados e a aritmética sobre eles |
| `crates/fl-engine` | o modelo no processador, sem aproximações |
| `crates/fl-chat` | os formatos de conversa dos dois modelos: mensagens, raciocínio e ferramentas |
| `crates/fl-server` | as APIs, a fila, o cache de conversa e a escolha dos tokens |
| `crates/fl-cpu` | conjunto de instruções e nós NUMA |
| `crates/frontland` | a linha de comando |

Os créditos de terceiros estão em [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
