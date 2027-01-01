# Closer agreement, better forecasts? Collective intelligence in teams of AI agents

The study compares Weles with 12 external models on **214 questions**. All questions have recorded outcomes and complete final votes. We retained one question per measurement, decision criterion, election result or match, giving priority to paired FutureSearch questions and then to the lowest question ID.

## How we calculate Weles forecasts

For each question, we use all three final votes in a team of three or the middle three in a team of five. We clip the retained probabilities to [0.001, 0.999], average their log odds and convert the result back to a probability. Where applicable, we apply the coefficients in `calibration.csv` using the matched contract price from `quotes.csv` when a market weight is specified. We round the resulting probability to four decimal places for the model ranking.

Comparisons between rounds use the 120 questions with both rounds available.

## Reproduce the results

Run from this directory with Python 3.12. Numerical analyses run offline using the standard library.

```sh
python3.12 reproduce.py
```

The script verifies the input files, reproduces Tables 1–4 and checks the results against `expected.json`. The mean Brier score is **0.1601** for Weles and **0.1927** for the simple average of the 12 model forecasts. To generate Figures 1–4, install Matplotlib and run `python3.12 reproduce.py --figures`.

## Data and outputs

Use `id` to match questions across files. In `futuresearch.csv`, use `question` to join to `panel.csv`. Start with `questions.csv` for wording and sources, `panel.csv` for forecasts and outcomes, and `rounds.csv` for votes.

The script saves the tables, model rankings and sensitivity analyses in `results/`.

## Attribution

[Przemysław Janiszewski and Krzysztof Trzcianowski](CITATION.cff) · [CC BY 4.0](LICENSE)
