# Deployment checklist (without Docker)

- [ ] Upload this folder's contents to GitHub.
- [ ] Confirm `Backend/requirements.txt` and `Backend/best_house_price_model.pkl.zip` are committed.
- [ ] Deploy the `render.yaml` Blueprint on Render.
- [ ] Wait for the Flask API service and React static site to become Live.
- [ ] Check the API `/health` endpoint and then test a prediction through the frontend.

The Flask service installs Python libraries with `pip install -r requirements.txt`. The React frontend uses npm and its `package.json`/`package-lock.json`; there is no Python requirements file for React.
