# ICASSP 2027 format-compliance record

Status: **provisional page-budget scaffold only; not a submission artifact**  
Last checked: 2026-08-18 (Asia/Shanghai)

## Target and authoritative sources

- Target: ICASSP 2027 regular initial submission.
- Conference call: <https://2027.ieeeicassp.org/call-for-papers/>
- Conference publishing options: <https://2027.ieeeicassp.org/publishing-and-paper-presentation-options/>
- IEEE conference authoring tools and generic templates: <https://conferences.ieeeauthorcenter.ieee.org/write-your-paper/authoring-tools-and-templates/>
- Current regular-paper deadline shown by the conference: 2026-09-16. The portal time zone has not been independently verified, so no local cutoff is inferred here.

The current conference material allows at most four pages of technical content, including figures and references. Its CFP PDF describes an optional fifth page limited to references, funding acknowledgements, and a compliance-with-ethical-standards statement. The live submission portal and final ICASSP 2027 author kit remain the controlling sources if their instructions differ.

## Local scaffold and limitations

`venue/SafeTTA-MRI_page_budget.tex` uses the generic `IEEEtran` conference class installed with TeX Live. It is useful for an early two-column page-budget test, but it is **not represented as the final ICASSP 2027 template**. The scaffold intentionally retains explicit result, author, governance, and citation-verification placeholders. It must not be uploaded.

The scaffold compiled successfully with TeX Live 2024 on 2026-08-18 to `venue/SafeTTA-MRI_page_budget.pdf`: four US-letter pages total (612×792 PDF points), with technical placeholders on pages 1--3 and references on page 4. It was recompiled after the fixed-seed inference, material-harm upper-confidence-bound rule, and canonical-VarNet/project-split-TTT wording were synchronized. All four pages were rendered at 160 dpi and inspected; text, tables, equations, and placeholders are legible with no clipping, overlap, or overfull boxes. Page 1 is intentionally dense, page 2 preserves compact result footprints, page 3 intentionally retains substantial empty capacity for real result interpretation, and page 4 contains the provisional references. All PDF fonts are embedded Type 1 subsets. Three intentional underfull warnings remain around placeholder material; neither those warnings nor the current empty capacity proves that the completed manuscript will fit.

Build-record SHA-256 values (not a formal study seal):

- TeX source: `5c8dfe0f90ff5ee281e0205818c0727f1ebf61da2e68602dc85900dcdd0a3403`
- compiled PDF: `4c7093fafe38e127420ca596c671c9426e92322f724288fed9db5fcfec9eb22a`

Before submission, a responsible author must:

1. obtain the final ICASSP 2027 template or verify that the portal explicitly accepts the generic IEEE conference template;
2. replace the scaffold with the final author kit without changing margins, fonts, spacing, or column geometry;
3. render a clean PDF whose technical content ends by page 4 and whose optional page 5 contains only permitted material;
4. confirm author/anonymity mode, EDICS, PDF eXpress or portal validation, embedded fonts, accessibility expectations, and the exact deadline/time zone;
5. remove every internal marker (`RESULT REQUIRED`, `HUMAN VERIFICATION REQUIRED`, claim/evidence IDs, and this readiness notice);
6. insert only evidence-backed results generated from the sealed workflow, and manually verify all references and declarations.

## Page-budget allocation

The current target allocation is deliberately strict:

| Technical section | Approximate two-column budget |
|---|---:|
| Abstract + introduction/related boundary | 0.65 page |
| Method + leakage-controlled data-flow figure | 1.25 pages |
| Experimental protocol + compact comparison definition | 0.65 page |
| Results table/interaction plot/worst-case panel | 1.05 pages |
| Discussion, limitations, conclusion | 0.40 page |

Schema details, hashes, ledger serialization, and operational commands belong in the reproducibility package rather than the four-page scientific narrative. If real results cannot fit legibly under this allocation, the story or comparator set must be narrowed before submission; font or margin manipulation is not an acceptable remedy.

## Release gate

The page-budget PDF becomes a submission-candidate artifact only after all of the following are true:

- lawful data access and institutional governance/ethics determinations are evidenced;
- the final protocol is sealed before test-target inspection;
- the expanded strong-comparator and central-ablation design is implemented and included in that seal;
- the expected grid is complete and its terminal result bundle passes tamper-evident analysis;
- confirmatory statistics pass the prespecified calibration and reporting checks;
- authors, affiliations, funding, conflicts, contributions, availability, and AI-assistance statements are completed by responsible humans;
- the bibliography and novelty boundary are manually rechecked against primary sources;
- the final ICASSP 2027 template and portal validate the PDF.
