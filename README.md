# Tree main-eigenvalues enumeration

Setup
- python -m venv .venv && source .venv/bin/activate
- pip install -r requirements.txt

Run
- python analyze_trees_main_eigs.py

Notes
- Uses NetworkX nonisomorphic_trees for n <= 7
- Adjacency matrix; a main eigenvalue has an eigenspace not orthogonal to the all-ones vector