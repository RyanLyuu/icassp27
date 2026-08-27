# Internal page-budget scaffold

`SafeTTA-MRI_page_budget.tex` is an internal, non-submittable pressure test built with the generic
TeX Live `IEEEtran` conference class. It is not the final ICASSP 2027 author kit. The red markers,
placeholder figures/tables, unresolved author line, and generic-template notice are intentional.

Build from this directory:

```powershell
latexmk -pdf -interaction=nonstopmode -halt-on-error SafeTTA-MRI_page_budget.tex
```

The bibliography is read from `../references.bib`. Every candidate entry still requires final
human verification. The compiled PDF must remain an internal artifact until the gates in
`../ICASSP2027_format_compliance.md` are closed.
