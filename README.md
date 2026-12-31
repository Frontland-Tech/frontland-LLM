# Frontland LLM

Engine em Rust para rodar modelos de IA localmente, só por linha de comando. O alvo inicial é um par de
Xeon X5670 (SSE4.2, sem AVX) com uma Quadro P6000 (Pascal, `sm_61`), e os modelos Qwen4-35B-A3B e
Qwen3.8-Flash-Next.

**Estado: Fase 1.** Roda o Qwen4-35B-A3B inteiro no processador, de forma exata e lenta: é a referência para os
kernels de GPU. O Flash-Next abre, mas ainda não roda. Não há GPU nem servidor ainda.
O caminho até lá está em [docs/PLANO.md](docs/PLANO.md).

## Compilar

Precisa de Rust 1.90 ou mais novo. O binário roda em qualquer x86-64 com SSE4.2.

```sh
cargo build --release
```

## Usar

```sh
target/release/frontland run modelo-00001-of-00002.gguf "Por que o céu é azul?"
target/release/frontland doctor
target/release/frontland inspect modelo-00001-of-00002.gguf
target/release/frontland tokenize modelo-00001-of-00002.gguf "Olá, mundo" --pieces
```

## Testar

```sh
cargo test --workspace
```

Os arquivos de referência dos testes vêm de fora deste projeto, pelos scripts em `tools/`: ids da biblioteca
`tokenizers`, pesos decodificados pelo `gguf` e logits da implementação oficial do Qwen4 no `transformers`.

## Código

| Pasta | O que faz |
| --- | --- |
| `crates/fl-gguf` | arquivos GGUF: metadados, tensores sem cópia, modelos divididos |
| `crates/fl-model` | dimensões da arquitetura `qwen4exp`, lidas e conferidas |
| `crates/fl-tokenizer` | tokenizer Qwen e decodificação em fluxo |
| `crates/fl-tensor` | pesos quantizados e a aritmética sobre eles |
| `crates/fl-engine` | o modelo no processador, sem aproximações |
| `crates/fl-cpu` | conjunto de instruções e nós NUMA |
| `crates/frontland` | a linha de comando |

Os créditos de terceiros estão em [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
