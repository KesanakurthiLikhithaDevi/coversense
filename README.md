# CoverSense website

Upload a book cover and get its predicted genre, a confidence score and the runner-up guesses.
Standalone project: no TellTale code or database is needed.

## Run it
1. Put your trained model next to `app.py`: `coversense_model.pt` (single-file export, section 17 of the notebook) or `best_model_grouped.pth`.
2. `pip install -r requirements.txt`
3. `python app.py`
4. Open http://127.0.0.1:5000 and drop a cover on the page.

`index.html` is one self-contained page (pink "Rose Library" design, no build step). The green or red badge under the headline shows whether the model server is reachable.

## Optional: "Visually similar covers"
Run `python build_index.py --ckpt coversense_model.pt --split train_split_grouped.csv` once (see the header of that file for the path options). It writes `index.npz`; after that the page shows a "Visually similar covers" row under each result. Without it the row is simply hidden.

## Design preview
Open `index.html#preview` to see the result layout with clearly labelled sample numbers (not a real prediction). This is for checking the design only.

## Honest status
The page and API are tested only with a stand-in model in this environment; run it once with your real checkpoint to confirm. Reported results so far: 25.1% top-1 on 33 genres, and 39.5% top-1 / 76.5% top-3 on the first automatic 9-group run; the hand-made 10-group notebook has not been run yet.
