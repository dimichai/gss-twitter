# Data

| File | In git | Source |
|---|---|---|
| `obfuscations.csv` | yes | Term → replacement for each obfuscation condition: `A_Neutral` (Neutral), `B_Nonce` (Nonce, set A), `C_RandomReal` (Unrelated), `D_RandomNonce` (Nonce, set B). Rows in capitals are section headers. |
| `news/{none,neutral,randomreal,nonce,randomnonce}.json` | yes | The 200 HuffPost articles of the obfuscation paper, one file per condition. `none.json` is the original text; the other files replace the persona terms with `obfuscations.csv` and every other named entity (people, organizations, places, products, events) with a label of the condition's type. The replacement of other named entities was done by hand, so these files are the reference. |
| `anes_timeseries_2020_csv_20220210.csv` | no | [ANES 2020 Time Series Study](https://electionstudies.org/data-center/2020-time-series-study/). Download the CSV release of 2022-02-10 (free registration) and place it here. |
| `News_Category_Dataset_v3.json` | no | [News Category Dataset v3](https://www.kaggle.com/datasets/rmisra/news-category-dataset) (Misra, 2022; CC BY 4.0), 209,527 HuffPost items. Used by the ablation paper. Download and place it here; both JSON Lines (as distributed) and a JSON array work. |
