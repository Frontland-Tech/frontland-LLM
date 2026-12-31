# Frontland LLM

Engine em Rust para rodar modelos de IA localmente, só por linha de comando. O alvo inicial é um par de
Xeon X5670 (SSE4.2, sem AVX) com uma Quadro P6000 (Pascal, `sm_61`), e os modelos Qwen4-35B-A3B e
Qwen3.8-Flash-Next.

**Estado: Fase 0.** Lê e confere arquivos GGUF, a configuração dos modelos e o tokenizer. Ainda não gera texto.
O caminho até lá está em [docs/PLANO.md](docs/PLANO.md).

## Compilar

Precisa de Rust 1.90 ou mais novo. O binário roda em qualquer x86-64 com SSE4.2.

```sh
cargo build --release
```

## Usar

```sh
target/release/frontland doctor
target/release/frontland inspect modelo-00001-of-00002.gguf
target/release/frontland tokenize modelo-00001-of-00002.gguf "Olá, mundo" --pieces
```

## Testar

```sh
cargo test --workspace
```

`tools/tokenizer_golden.py` gera os ids de referência com a biblioteca `tokenizers` da Hugging Face.

## Código

| Pasta | O que faz |
| --- | --- |
| `crates/fl-gguf` | arquivos GGUF: metadados, tensores sem cópia, modelos divididos |
| `crates/fl-model` | dimensões da arquitetura `qwen4exp`, lidas e conferidas |
| `crates/fl-tokenizer` | tokenizer Qwen e decodificação em fluxo |
| `crates/fl-cpu` | conjunto de instruções e nós NUMA |
| `crates/frontland` | a linha de comando |

Os créditos de terceiros estão em [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
