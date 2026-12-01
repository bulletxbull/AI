# AETHER benchmark — bazowy (etap 1)

wątki: 6 · model: ~/.aether/runs/chat/model.aew · tokenizer: ~/.aether/runs/chat/tokenizer.json

## Tokenizer (4.2 MB tekstu, 4004145 znaków, 1089665 tokenów)

| test | czas | znaki/s | tokeny/s |
|---|---:|---:|---:|
| kodowanie bez cache | 0.28 s | 14.08 M | 3.83 M |
| kodowanie z cache słów | 0.16 s | 25.08 M | 6.83 M |
| dekodowanie | 0.019 s | 214.5 M | 58.4 M |

bezstratność (decode(encode(x)) == x): tak

## Silnik inferencji

| wariant | wczytanie | TTFT (32 tok.) | TTFT (256 tok.) | tok/s | opóźnienie p50 | p95 | RSS |
|---|---:|---:|---:|---:|---:|---:|---:|
| f32 | 0.05 s | 27 ms | 165 ms | 277 | 3.58 ms | 3.87 ms | 215 MB |
| int8 | 0.04 s | 30 ms | 180 ms | 461 | 2.12 ms | 2.47 ms | 169 MB |

szczytowe RSS procesu: 219 MB
