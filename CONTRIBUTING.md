# Contributing

This page is for people who work on JaxHPLean itself. The page explains how to build and check the project, where the files are, how to add a result and how to change the JAX front end.

## Build and check

Run these commands in a clone of the repository, after the install steps of the [user guide](docs/user-guide.md#install):

| Command | What it does |
| --- | --- |
| `lake exe cache get` | Downloads the compiled Mathlib. |
| `lake build` | Builds the library and the executable `scaling-check`. The certifier `scaling-certify` is not a default target, so build the certifier with `lake build scaling-certify`, or let `lake exe scaling-certify` build the certifier on its first run. |
| `lake build Conjectures` | Builds the open conjectures. It prints exactly two `sorry` warnings. |
| `lake test` | Builds the tests in `JaxHPLeanTest/`, which use the library as another project would. |
| `lake lint` | Runs the linters from Batteries that Mathlib uses, which find unused hypotheses, bad `simp` lemmas and similar problems. |
| `lake env lean Audit/Axioms.lean` | Fails if a declaration of `JaxHPLean` depends on an axiom other than `propext`, `Classical.choice` and `Quot.sound`. With `AUDIT_CONJECTURES=1` before the command, the check audits `Conjectures` instead. |
| `python3 scripts/verify.py` | Scans the sources for `sorry`, `admit`, `axiom` and `native_decide`, and checks that Mathlib is at the pinned revision. Then the script builds the project, runs the axiom check, and runs `scaling-check` twice to compare the two JSON outputs byte for byte. The script audits `Conjectures` too. |
| `python3 scripts/verify_core.py` | Compiles every file of both executables with the bundled Lean alone, so that no file can import Mathlib, and runs the checker. It never calls Lake. |
| `.venv-scaling/bin/python scripts/verify_fc.py` | Reads the 13 example networks from their symbolic traces, and compares the resulting manifests, reports and certificates with the committed copies. The script also replays each certificate on its own, and runs the 80 Python tests and the negative controls. The script runs only in `.venv-scaling`, with exactly the packages of `requirements.txt`. With `--update`, the script rewrites the examples for review with `git diff`. |
| `lake comparator --config Audit/comparator/comparator.json --paranoid` | Checks, in the six kernels that ship with Lean, that the library proves exactly the statements of the comparator challenge. The comparator needs `bubblewrap`, which exists only on Linux, so on macOS you add `--inadvisably-no-sandbox`. |
| `lake env leanchecker JaxHPLean` | Replays the whole library in the kernel. `leanchecker` loads Mathlib once per thread, so with the default number of threads it needs more than 16 GB of memory. `LEAN_NUM_THREADS=1` lowers the memory use. |
| `lake build JaxHPLean:blueprint Conjectures:blueprint` | Builds the blueprint from the tags in the Lean files. |

The axiom check, `lake lint` and `leanchecker` read the compiled files, so run `lake build` first. The scripts write their records into `.build/records/`, which git does not track. The [release notes](docs/release-notes.md#checks) quote the numbers from the last run of these checks.

### The source rules

`scripts/verify.py` rejects `sorry`, `admit`, `axiom` and `native_decide` outside comments in `JaxHPLean/`, `JaxHPLean.lean` and two of the test files. `scripts/verify_fc.py` applies the same check to the certifier and to every file that the certifier imports. `scripts/verify_core.py` compiles the files of both executables without Mathlib. In this version, scripts check only some of the following rules, so you have to follow the rest of the rules by hand:

- Follow the import order of the folders in [the table below](#where-things-are). Use only core Lean in the Lean files of `IR/` and `Jax/`, and in the three executable files of `Checker/`.
- Give a blueprint tag to every definition and result that the blueprint needs, in `Desiderata.lean`, `Conjectures.lean` or `JaxHPLean/Blueprint.lean`. Each tag has a unique label with the [right prefix](#add-a-result) and is placed in `blueprint/src/content.tex`. Do not tag other declarations.
- Start each file with the copyright header and the `module` keyword, and write docstrings.
- Do not use `sorry` outside `Conjectures.lean` and the comparator challenge. Do not use `admit`, `axiom`, `native_decide`, new notation or `import Mathlib` at all.

### The axiom check

A proof with `sorry` still compiles, with only a warning. The command `#print axioms` reveals a proof of this kind, but only for one theorem at a time. `Audit/Axioms.lean` checks every declaration of a library, including the private declarations:

- The check imports the library with its private declarations and theorem bodies, because an audit from inside a module once missed a `sorry` in a private lemma.
- The check also finds `native_decide` and new axioms, even when a proof gets them from a lemma that the proof uses.

Axiom checks are common in Lean projects, but there is no standard file for these checks. `Audit/Axioms.lean` is adapted from [cliquefree](https://github.com/ed359/cliquefree), by way of ProbLib.

For `Conjectures`, the check works the other way round:

- Every theorem of `Conjectures` must depend on `sorryAx`, and on no axiom other than the three allowed axioms.
- The two conjectures must use `sorry` themselves, so that the check reports a conjecture that is proved by accident. The corollaries of the conjectures, on the other hand, must not.
- The check of `JaxHPLean` also fails if any other module of the project imports `Conjectures`.

The axiom check was tested with the following planted mistakes, and the check reported each mistake:

- a `sorry` in a private lemma, in a public theorem and in a definition
- a `native_decide`
- a new axiom that a theorem uses
- a test module that imports the conjectures
- a conjecture proved from a lemma instead of its own `sorry`

The certifier has its own axiom check. `scaling-certify` reports a verdict as proved only if the theorem behind the verdict uses no axiom beyond the three allowed axioms ([Jax/Certify.lean](JaxHPLean/Jax/Certify.lean)). However, the certifier does not check whether a statement says what it should.

### On GitHub

[ci.yml](.github/workflows/ci.yml) runs on every pull request and every push to `main`. The workflow runs these checks:

- the build with the conjectures
- `lake test`
- `lake lint`, and the same linters on the executables
- the blueprints
- the replay scripts, with the axiom check
- the JAX workflow
- the front end on 90 generated networks
- the comparator inside the sandbox

`ci.yml` does not run `leanchecker`, which needs more memory than a GitHub runner has.

### The website

The website is a map of all results. [LeanBrowse](https://github.com/KevHH/LeanBrowse) makes the website on your computer from the compiled blueprint, and GitHub only serves the finished files from the branch `gh-pages`. [scripts/website.sh](scripts/website.sh) makes the website with LeanBrowse v0.2.0. Download the ZIP named `LeanBrowse-v0.2.0` from [LeanBrowse's releases](https://github.com/KevHH/LeanBrowse/releases) (not "Source code"), and unpack the ZIP into a new folder. The script stops if that folder holds another version of LeanBrowse. On the website, the links to the documents of LeanBrowse lead to [LeanBrowse's website](https://kevhh.github.io/LeanBrowse/).

From the project root, run `scripts/website.sh path/to/LeanBrowse`. The script builds the blueprints of `JaxHPLean` and `Conjectures`, and writes the site to `site/` in the project root, replacing the old site. The script also writes a file `.nojekyll`, which makes GitHub Pages serve the files as they are. The script takes the sources from the last commit but the compiled blueprint from your local build, so commit your changes first. To try the site before a commit, stage your changes with `git add` and run `scripts/website.sh path/to/LeanBrowse --index`.

Open `site/index.html` to check the site. To publish the site, replace the branch `gh-pages` with the new files:

```bash
git -C site init -b gh-pages
git -C site add -A
git -C site commit -m "Website"
git -C site push --force https://github.com/KevHH/JaxHPLean.git gh-pages
```

The published branch always has one commit, so old copies of the site do not make the repository larger. The first time you publish, choose this branch in the repository's settings, under Pages. The site is then at https://kevhh.github.io/JaxHPLean/. If you remove or rename tags, delete the stale files in `.lake/build/blueprint` before you make the site again. Otherwise, the site keeps the entries of the old tags.

## Where things are

The core library is in `JaxHPLean/`, with one folder per subject. The table below lists the folders bottom-up, in the same order as [JaxHPLean.lean](JaxHPLean.lean). In other words, a folder imports only the folders above it in the table, or files in the same folder. The namespaces do not follow the folders, i.e. a declaration keeps its short name.

| Folder in `JaxHPLean/` | Content |
| --- | --- |
| `IR/` | The code that `scaling-certify` and the certificates evaluate. The files use core Lean only and import only `IR/`. The folder holds the dense-chain IR (intermediate representation), explicit Runge–Kutta methods as data, a declared setup and arithmetic on width exponents. It also holds the exact feature movement of the first step, and the scalar model of one hidden identity layer, whose limit is computed on rationals. |
| `Foundations/` | Mathematics without networks. The files import only Mathlib and `Foundations/`. The folder covers vectors, residual updates and ReLU, as well as averages, mean squares, pairings and root mean squares. It also covers Gaussian moments, tails and laws, the sampling error of an empirical mean, resampling a Gaussian matrix given an observation, and events too rare to cover a sample space. |
| `Optimizers/` | Optimizer steps on an abstract parameter space. The folder covers AdamW and its bounds, explicit Runge–Kutta steps, runs and stable ranges, and training through a linear constraint, including tied weights. |
| `Networks/` | Network families other than the transformer. The folder covers the dense chain (its initialization, the exact criterion for its stability, its training and the rescaling invariance), Gaussian residual networks of any width and depth, and layers that are linear in their parameters. |
| `Checker/` | The residual-chain moment checker and the executable `scaling-check`. `Syntax.lean`, `Fixtures.lean` and `Main.lean` use core Lean only. |
| `Jax/` | The JAX workflow. The Lean files use only core Lean and `IR/`. `Manifest.lean` reads and writes the manifest, `Verdict.lean` decides the constraints, `Certificate.lean` writes the certificate, and `Certify.lean` is `scaling-certify`. `python/` holds the front end and its tests. |
| `MuP/` | Maximal update parametrization. `LinearNetwork/` treats the linear network with one hidden layer under SGD (`Theory.lean`), under Runge–Kutta methods (`RungeKutta.lean`) and for every parametrization whose steps stay bounded (`BoundedSteps.lean`), and links this network to the IR. `ScalarReLU/` treats the first step of one ReLU layer. |
| `CompleteP/` | The transformer of any shape under AdamW. The folder imports nothing from `Checker/`, `Networks/` or `MuP/`. The subfolders, bottom-up, are `Model/`, `Examples/`, `Initialization/` (Desideratum 1), `Probability/`, `Signal/`, `Attention/` and `MLP/` (Desideratum 2, and these two subfolders do not use each other), and `Remainder/` and `Weights/` (Desideratum 3). Many theorems hold for any shape but only for one training sample, and Part II of `Desiderata.lean` says which theorems have this restriction. |

`Desiderata.lean` uses every folder of the table. `DesiderataProofs.lean` holds the lemmas behind the step-size results, and `DesiderataExamples.lean` shows that concrete layers meet the premises of the results on constrained layers. `Blueprint.lean` holds the tags of all supporting definitions and results, from every folder. Only `Blueprint.lean` and `Desiderata.lean` import LeanArchitect. `JaxHPLean.lean` imports the core library grouped by folder, so you can use this file as the module map.

Besides the library:

| Folder or file | Content |
| --- | --- |
| `Conjectures.lean` | The open conjectures, stated as theorems proved by `sorry`. The conjectures form a library of their own, which is not a default target. No other module imports `Conjectures`. |
| `JaxHPLeanTest/` | The Lean tests, which `lake test` runs. The tests are not part of `import JaxHPLean`. |
| `Audit/` | [The axiom check](#the-axiom-check), the inventory of a certificate that `scripts/verify_fc.py` uses, and the comparator challenge with its own [README](Audit/comparator/README.md). |
| `scripts/` | The replay scripts listed in [Build and check](#build-and-check), and the module `audit.py` that these scripts share. The folder also holds `website.sh`, which makes [the website](#the-website). |
| `examples/` | The example networks in JAX, with their manifests, reports and certificates. The [README of the folder](examples/README.md) lists the networks. |
| `.github/` | The checks that run [on GitHub](#on-github). |
| `blueprint/src/` | The chapters of the blueprint. The statements themselves are in the Lean files. |
| `docs/` | The documentation pages and the bibliography. |

## Add a result

1. Search Mathlib and this library first. Put the result into the highest row of the table of library folders that has everything the result needs.
2. State headline results in `Desiderata.lean`, in the right section. The sections are for definitions (which claim nothing), for assumptions, and for what is proved or refuted.
3. Give every definition and result that the blueprint needs a blueprint tag with a label, a title and a statement. The label starts with the kind of declaration (`def:`, `lem:` or `thm:`) or with its role (`des:` for a desideratum, `asm:` for an assumption, `ref:` for a refutation and `open:` for a conjecture). A headline result has its `@[blueprint]` tag in `Desiderata.lean`. A supporting definition or result, from any folder, has an `attribute [blueprint …]` line in `JaxHPLean/Blueprint.lean`.
4. Import a new module in `JaxHPLean.lean`, and place the tags of the new module in `blueprint/src/content.tex`.
5. An open statement goes into `Conjectures.lean` as `theorem … := by sorry`, with a docstring that starts with "Open conjecture." and with an `open:` tag. Do not use `sorry` anywhere else, and do not use new axioms or `native_decide` at all. Finally, run the build, the tests, `lake lint` and the axiom check.

## Change the JAX front end

- Only [Jax/Manifest.lean](JaxHPLean/Jax/Manifest.lean) decides which manifests are valid. The Python code does not write Lean source, decide which theorems apply or judge a manifest.
- The reader [adapt.py](JaxHPLean/Jax/python/scaling_frontend/adapt.py) maps each equation of one symbolic trace to the IR or rejects the equation, and reads every factor exactly. Numeric comparisons belong in the tests as independent oracles, for example in [test_converter_grammar.py](JaxHPLean/Jax/python/tests/test_converter_grammar.py), and not in `adapt`.
- The lists of keys that `Manifest.lean` accepts are compared with the keys of a JSON object in sorted order, so keep each list sorted.
- The certifier writes Lean names inside strings, in `Certify.lean`, `Certificate.lean` and `Verdict.lean`. If a name is renamed in the library but not in a string, the library still builds, and the error appears only when `scaling-certify` runs. `scripts/verify_fc.py` certifies every example, so the script finds the stale name.
- After a change to the front end, run `scripts/verify_fc.py --update`, and review the changes to `examples/` with `git diff`. Then run the script again without `--update`.
