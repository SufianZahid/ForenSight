# Git setup and daily workflow (ForenSight)

This guide takes you from nothing to pushing your own work. Follow section 1
once, then use section 3 every day.

## 1. One-time setup

### 1.1 Install Git
- **Windows:** download from <https://git-scm.com/download/win> and install
  with the default options. Or in PowerShell: `winget install Git.Git`
- **Mac:** run `git --version` in Terminal; macOS offers to install it.

Close and reopen your terminal, then check: `git --version`

### 1.2 Tell Git who you are (important for marking)
The instructor sees who did what from the **name and email on each commit**.
Use the same email as your GitHub account:

```bash
git config --global user.name  "Your Full Name"
git config --global user.email "the-email-on-your-github-account@example.com"
```

### 1.3 Accept the collaborator invite
Sufian adds you as a collaborator. Accept the invite from the email GitHub
sends, or at <https://github.com/notifications>.

### 1.4 Download (clone) the project
```bash
cd Desktop
git clone https://github.com/SufianZahid/ForenSight.git
cd ForenSight
```
The first push asks you to log in to GitHub in the browser. That is normal.

## 2. How Git works in 30 seconds

| Word | Meaning |
|---|---|
| **repository (repo)** | the project folder, with its full history |
| **commit** | a saved snapshot of your changes, with a message |
| **push** | upload your commits to GitHub |
| **pull** | download teammates' commits from GitHub |
| **conflict** | two people changed the same lines; Git asks you to choose |

## 3. Daily workflow

Always **pull before you start** and **push when you finish**.

```bash
git pull                          # 1. get everyone's latest work
# ... edit your files ...
git status                        # 2. see what you changed
git add src/data_pipeline/degrade.py       # 3. choose files to save (or: git add .)
git commit -m "Add JPEG quality grid to degradation pipeline"   # 4. snapshot
git pull                          # 5. get anything pushed meanwhile
git push                          # 6. upload
```

Good commit messages say *what* changed: "Add Model B training loop", not
"update" or "fix".

## 4. Rules for our team

1. **Work in your own folder** (`src/data_pipeline/`, `src/models/`, `src/evaluation/`).
   This avoids conflicts and makes your work easy to see.
2. **Never commit datasets, images, model checkpoints or `.env` files.**
   `.gitignore` already blocks `data/`, `*.pt`, `*.pth` and PDFs in `papers/`.
   Share large files via Google Drive and put the link in a README.
3. **Commit small and often**, at least once per working session.
4. **Don't use `git push --force`.**

## 5. Fixing common problems

| Problem | Fix |
|---|---|
| `rejected ... fetch first` when pushing | Run `git pull`, then `git push` again. |
| `CONFLICT` after pull | Open the file, keep the right lines between `<<<<<<<` and `>>>>>>>`, delete the markers, then `git add <file>`, `git commit`, `git push`. |
| Committed a file by mistake (not pushed yet) | `git reset HEAD~1`: undoes the commit, keeps your edits. |
| Want to throw away your edits to one file | `git restore <file>` (cannot be undone). |
| Pushed something private | Tell Sufian at once; do not try to fix it alone. |

## 6. Using VS Code instead of commands

VS Code has Git built in: open the folder, then click the **Source Control**
icon (left bar). Type a message, click **Commit**, then **Sync Changes**.
That does the same as the commands in section 3.

## 7. Learn more
- Official Git handbook (15 min): <https://docs.github.com/en/get-started/using-git/about-git>
- Free Pro Git book: <https://git-scm.com/book/en/v2>
- Interactive practice: <https://learngitbranching.js.org>
