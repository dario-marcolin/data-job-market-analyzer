# Gold set – labelling guide

`gold_labels.csv` contains 60 candidate posts (4 per year, 2012–2026), drawn
by `make_gold_sample.py`. Read the `text` column and fill in the other columns
**from the text only**, following the same rules as the LLM prompt. Do not
look at the LLM answers while labelling.

We label only the fields the analysis relies on: data role or not, skills,
salary. The other extracted fields (seniority, remote, country) are not
evaluated.

The file can be opened with Google Sheets, Numbers or Excel. Save it again as
**CSV (UTF-8)**, with the same column names.

## General rules

- Leave a cell **empty** when the post does not state the information.
- Lists: items separated by `; ` (semicolon and space), e.g. `Python; SQL; Spark`.
- Only the roles the post is **hiring for** count, not people already in the team.

## Columns

| Column | What to write | Example |
|---|---|---|
| `is_data_role` | `TRUE` if at least one open role is a data / AI role, else `FALSE`. A generic role ("Software Engineer") is not a data role. | `TRUE` |
| `skills` | Technical skills needed for the data / AI roles, as written, short names. Leave out skills that belong only to other roles. Include a stack shared by all roles. Empty if `FALSE`. | `Python; Spark; machine learning` |
| `salary_min`, `salary_max` | Plain numbers, as written (120k → `120000`). One value → same in both. | `120000` |
| `salary_currency` | ISO 4217 code, only if stated or obvious from the symbol (`$` in a US post → `USD`). | `EUR` |
| `salary_period` | `year`, `month`, `day` or `hour`. | `year` |
| `notes` | Anything doubtful, to discuss later. | `role is half data, half backend` |

## Time

About one minute per post, so about one hour in total. It can be split over
several sessions: the file is never overwritten by the script.
