# VFE-board QC peak finding (ML) — Runbook (detail): Google Docs (`gdocs`) gotchas

**Main detail:** `RUNBOOK_vfe_peak_ml-DETAIL.md` — overview, steps index, changelog.
**Other gotchas:** `RUNBOOK_vfe_peak_ml-DETAIL-gotchas.md` — everything not about Google Docs / `gdocs`.
**Card:** `RUNBOOK_vfe_peak_ml.md` — commands only.

Split out of `RUNBOOK_vfe_peak_ml-DETAIL-gotchas.md` on 2026-12-03 (size gate); entries kept verbatim, in order.

## Gotchas
- **Symptom:** AST diffs of untouched Google Doc tabs or Google Slides between pre-edit and post-edit JSON snapshots
  report dozens of changed paths even when nothing on those tabs/slides was modified (steps 120–123).
  **Cause:** Google Docs/Slides signed image URLs (`contentUri` in Docs, `contentUrl` in Slides) rotate their query
  tokens on every API read.
  **Fix:** partition `.contentUri`/`.contentUrl` leaf differences separately from structural AST diffs and assert `0`
  structural diffs on every untouched tab/slide.
- **Symptom:** sequential `gdocs mutate insert-image-from-file` or `replace-image-safe` loops over 40–80 PNGs fail
  mid-run with Drive `403 RATE_LIMIT_EXCEEDED` / `429` or `Error 400: Invalid requests[0].insertInlineImage: There was
  a problem retrieving the image` (steps 120, 122, 123).
  **Cause:** Google Drive rate-limits burst uploads and occasionally lags briefly before a newly created temporary link
  is fetchable by the Docs backend.
  **Fix:** space uploads by `1.5–1.6 s`, retry with exponential backoff (`8..75 s`) on `RATE_LIMIT_EXCEEDED`, `429`,
  `500`/`502`/`503`/`504`, `Timeout`, and `"problem retrieving the image"`, and persist a per-figure JSON checkpoint
  (`scratch/tab*_upload_progress.json`) so resumed runs skip already-inserted figures cleanly.
- **Symptom:** `gdocs mutate insert-image-from-file ... --tab <TAB_ID> --alt-title "..."` exits non-zero with
  `setting image alt-text: updating alt text: suggestion mode is not available; changes can only be applied directly`,
  yet the image was already inserted into the tab (step 130).
  **Cause:** the CLI inserts the inline image first and then issues a separate alt-text update request that rejects
  multi-tab documents.
  **Fix:** omit `--alt-title` on multi-tab Docs; if it already errored, inspect `gdocs readonly list-images --tab
  <TAB_ID> --json` and mark the already-inserted figure in the progress checkpoint before resuming so it is not
  duplicated.
- **Symptom:** `gdocs mutate create-tab` fails either with `accepts 1 arg(s), received 2` when the tab title is passed
  positionally, or with `Error 400: Invalid requests[0].addDocumentTab: The tab title cannot be longer than 50
  characters` (steps 133, 139).
  **Cause:** the CLI takes the title via `--title` (not as a second positional argument), and the Google Docs Tabs API
  enforces a hard 50-character cap on `tabProperties.title`.
  **Fix:** pass `gdocs mutate create-tab DOC_ID --title "<TITLE>" --index <N>` with every tab title `≤ 50` characters
  (e.g., `"Refined Forward Model & Superposition"`, 37 chars; `"Literature Review & Extrapolation Tests"`, 39 chars).
- **Symptom:** stacking 4 wide single-column waveform cards vertically (`4 × 1`, `~5:1` per card) or 4 paired rows
  (`4 × 2`, `W/H ≈ 0.80`) on a Letter Google Doc page renders vertically squished panels where `P0, A1, B1` details
  are hard to read (step 131).
  **Cause:** Google Docs caps embedded figure width at `468 pt` (`6.5 in`) and height to one page, shrinking tall
  4-row composites and turning `4 × 1` cards into thin ribbons.
  **Fix:** use balanced `2 × 2` grids (`11.4 × 9.8 in`) for 4-card continuous `P0, A1, B1` figures and split 2-column
  waveform composites to 2 cards per figure (`11.4 × 9.4 in`, `~1.6:1` per panel), with `~2.0:1` (`10.8 × 5.4 in`) for
  two-panel summary charts.
- **Symptom:** Unicode subscript/superscript letters in Google Docs (`ₖ` `U+2096`, `ᵐ` `U+1D50`) render as empty tofu
  boxes (`▯`) in exported PDFs (steps 135–136).
  **Cause:** Roboto in Google Docs lacks the Phonetic Extensions / extended Subscripts Unicode blocks
  (`U+2095–U+209C`, `U+1D2C–U+1D6A`).
  **Fix:** replace extended sub/superscripts with parenthesized ASCII labels (`(conv)`, `(ΔT to the −m power)`) in
  `scratch/gdoc_math_clean.py` and fail-fast on `TOFU_GLYPH_RE = re.compile(r"[\u2095-\u209C\u1D2C-\u1D6A]")` before
  upload and in `scratch/verify_tabs678.py`.
- **Symptom:** running `gdocs mutate batch DOC --tab <ID> -f append.json` without `--index` inserts the new section at
  the **top** of the tab instead of appending at the end (step 136).
  **Cause:** `gdocs mutate batch` defaults to `--index 1`.
  **Fix:** inspect live `body.content[-1].endIndex` via `gdocs readonly read ... --json` and pass
  `--index $((endIndex - 1))` (e.g., `--index 19490` for Tab 8 Section 6).
- **Symptom:** `gdocs mutate sed` truncates replacement text containing escaped slashes (`Before \/ After \/ Predicted`
  writes literal `Before \`), switching delimiter to `|` fails with `unknown sed command` (step 139), and an `-e`
  expression whose text contains a comma also fails with `unknown sed command` (step 142).
  **Cause:** `gdocs mutate sed` splits strictly on `/` without honoring `\/` escapes, does not support alternate sed
  delimiters, and splits `-e` arguments at commas.
  **Fix:** put expressions in a file and pass `-f file.sed` (commas are then safe); keep `/` and `&` out of
  replacements; to match a `/` in a pattern use `--regex` with `.`; when the replacement must contain `/`, use
  `gdocs mutate batch DOC_ID --tab <ID> -f fix.json` with `[{"op": "replace", "find": "...", "text": "..."}]` (exact keys
  `"find"` and `"text"`, not `"old"`/`"new"`). Always `--dry-run` first.
- **Symptom:** `gdocs: command not found`, then an auth error on the first `gdocs readonly read` (step 140).
  **Cause:** the `gdocs` CLI ships in a plugin `bin` folder that is not on `PATH`, and no OAuth token exists yet.
  **Fix:** `export PATH="$HOME/<gdocs-plugin-dir>/gdocs:$PATH"`, then run `gdocs auth login` once and approve it in the
  browser; the token is stored next to the plugin data and reused.
- **Symptom:** `gdocs mutate sed` reports `0` matches for text that is visibly in the doc (steps 140–142).
  **Cause:** the text sits in a table cell (plain expressions only see body paragraphs), or the pattern spans two
  text runs (a link, bold or font change splits the paragraph into runs).
  **Fix:** address table cells as `s/|T.R.C|old/new/` (table number 1-based per tab, then row, column, e.g.
  `|5.4.2|`); split a cross-run edit into one expression per run so link runs are kept; check link counts with the
  verifier afterwards.
- **Symptom:** an equation card replaced with `gdocs ... insert-image-from-file --replace` comes back at its natural
  pixel size, far wider than the page (step 141).
  **Cause:** `--replace` takes no width; the new image is inserted unscaled.
  **Fix:** in one `gdocs mutate batch` file, highest index first, pair `{"op":"delete-range","start":S,"end":S+1}`
  with `{"op":"insert-image-from-file","start":S,"image_path":"<abs png>","image_width":468}`.
- **Symptom:** `rateLimitExceeded` from `gdocs mutate batch` during the card swap (step 141).
  **Cause:** Docs API write quota per minute; a batch is one atomic `batchUpdate`, so a rejected call writes nothing.
  **Fix:** wait a minute, re-read the doc JSON and confirm the target index still holds the old image before rerunning
  an index-based batch; a blind rerun after a success would delete the new card.
- **Symptom:** Google Slides "Find and replace" from the browser pane types the text but replaces nothing; or the
  regex box stays unticked (steps 157, 159).
  **Cause:** the "Replace all" button was clicked by coordinate, or element refs were stale after the dialog was
  reopened; the regex ref pointed at the label text, not the box.
  **Fix:** re-find fresh refs after each reopen and click "Replace all" by ref; tick the regex box by coordinate and
  check with a zoom; keep each browser batch to at most 25 actions; after each replace, fetch
  `/presentation/d/<id>/export/txt` in the deck tab and check the text.
- **Symptom:** pictures cannot be put into Google Slides from the browser pane: clipboard write `NotAllowedError`, no
  paste event, and a local server (`127.0.0.1:8765`) cannot be fetched from the deck tab (step 159).
  **Cause:** the pane denies clipboard write and the Slides page blocks local connections.
  **Fix:** none in the pane; hand the PNGs to me to drop in, or build the deck locally in Beamer.
- **Symptom:** edits made from the browser pane show as an anonymous editor; the deck link opens for editing without
  sign-in (step 159).
  **Cause:** the pane is not signed in to Google, and the deck is shared with edit access by link.
  **Fix:** set sharing to Viewer or Commenter and send a `/view` link.
