# Segment Anything Way (Execucao Rapida)

Pipeline para segmentacao de UI em screenshots (LinkedIn e YouTube) com 4 fases:
1. Segmentacao visual
2. Poda semantica (OpenAI)
3. Reagrupamento por contexto (OpenAI)
4. Classificacao dos elementos (OpenAI)

## 1) Pre-requisitos

- Python 3.10+
- Dependencias do projeto

Instale:

```bash
pip install -r requirements_segment_batch.txt
```

## 2) Estrutura de pastas

Coloque as imagens nas pastas:

- linkedin_screenshots
- youtube_screenshots

Observacao: o script tambem aceita a pasta `likedin_screenshots` (com typo), se ela existir.

## 3) Configurar OpenAI (para fases 2, 3 e 4)

No PowerShell (sessao atual):

```powershell
$env:OPENAI_API_KEY="SUA_CHAVE_AQUI"
```

Persistente no Windows:

```powershell
setx OPENAI_API_KEY "SUA_CHAVE_AQUI"
```

Depois de `setx`, abra um novo terminal.

## 4) Executar

### Opcao A: Terminal (recomendado)

Rodar completo (fases 1-4):

```bash
python segment_batch_pipeline.py --model gpt-4o
```

Rodar sem OpenAI (somente fase 1):

```bash
python segment_batch_pipeline.py --no-openai
```

### Opcao B: Notebook

Abra `segment_batch.ipynb` e execute as celulas.

- `RUN_WITH_OPENAI = True` para fases 1-4
- `RUN_WITH_OPENAI = False` para apenas fase 1

## 5) Onde ficam os resultados

Saida por imagem:

- `outputs/<cenario>/<nome_imagem>/phase_1.json`
- `outputs/<cenario>/<nome_imagem>/phase_2.json`
- `outputs/<cenario>/<nome_imagem>/phase_3.json`
- `outputs/<cenario>/<nome_imagem>/phase_4.json`
- `outputs/<cenario>/<nome_imagem>/phase_4_overlay.png`

Resumo geral da execucao:

- `outputs/run_summary.json`

## 6) Erros comuns

- `OPENAI_API_KEY` ausente: fases 2-4 falham. Defina a variavel de ambiente.
- Pasta sem imagens: o cenario aparece como `no_images` no `run_summary.json`.
