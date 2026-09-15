# Pushing this to GitHub

The repo is already built and committed — git history and all. You just need to
create the empty remote and push, because this session's GitHub access is scoped
to pre-configured repositories and cannot create new ones.

Takes about two minutes.

## 1. Create the empty repo

Go to https://github.com/new and set:

- **Repository name:** `hindi-rag-thesis`
- **Visibility:** **Private**
- **Do NOT** tick "Add a README", ".gitignore" or "Choose a license" —
  the repo already has all three, and initialising would create a conflict.

Click *Create repository*.

## 2. Push

Unzip this folder somewhere sensible, then:

```bash
cd hindi-rag-thesis
git remote add origin https://github.com/krishna8399/hindi-rag-thesis.git
git push -u origin main
```

If git asks for a password, use a personal access token
(https://github.com/settings/tokens, scope `repo`), not your account password.

## 3. Invite your friend

On the repo page: **Settings → Collaborators → Add people**, enter their GitHub
username. On a private repo they will need to accept the emailed invitation
before they can see anything.

## 4. Check it worked

```bash
pytest -q          # should print: 21 passed
```

---

## Suggested first issues

Worth opening these so your friend knows where to look. Copy the titles:

1. **Run the full evaluation at n=100** — the experiment has not been run yet;
   everything else is blocked on this.
2. **Hybrid fusion: min-max normalisation vs Reciprocal Rank Fusion** — does the
   choice change rankings materially?
3. **Is chrF on the translated query the right RQ2 independent variable?** —
   alternatives are the retrieved context or the back-translated answer.
4. **Is the extractive prompt too aggressive on the Hindi side?** — it may
   disadvantage the pipeline whose model follows format instructions less well.
5. **Does Hindi EM/F1 need morphological normalisation beyond NFC + punctuation
   stripping?**
6. **Corpus fairness: are Wikipedia distractors sampled comparably in both
   languages?**

## A note on scope

Your friend reviewing the *code* is straightforwardly fine and a good idea.
Keep in mind that the thesis itself has to be your own work — so treat
suggestions on the pipeline as you would any code review, but write every word
of the thesis text yourself, and if their input shapes the research design in a
substantive way, mention it to Prof. Popović. That is a normal thing to
acknowledge, and much better raised early than discovered late.
