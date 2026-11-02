# Brief: translate one chunk of the ForgetMe report into French

The report is an end-of-studies research report (ENSAH, engineering school, Morocco) by
Hiba El Ouazi and Nourhane Elhouari on machine unlearning. The English text is final;
the French version must say exactly the same thing, no more, no less, in a clear academic
register ("nous"). A jury will read it. Do not summarize, simplify, add, drop or reorder
claims. Do not "improve" numbers, hedges or verdicts: hedges ("about", "at most", "not
measured", "exploratory") are part of the result and must survive translation.

## Structure: identical to the English chunk

- Same headings, same levels, same order; translate the heading text, keep `{-}` and the
  section numbers ("# 5. Results" -> "# 5. Résultats", "## 5.1 ..." keeps "5.1").
- Same paragraphs and list items, same tables (same rows, same columns, same `| --- |`
  lines). Keep `\|` escapes exactly as they are (e.g. `\|g\|`).
- Image lines `![caption](figures/x.png){...}`: translate the caption only; keep the
  path and the `{...}` part byte for byte. "Figure 1." stays "Figure 1.".
- Keep every inline code span (between backticks) byte for byte: file names, commands,
  settings. Keep bold (`**...**`) on the same phrases, so the count of bold spans is equal.
- Keep math and symbols as they are: epsilon, delta_M, tau, |g_t|, H_cal, H_eval, D \ F,
  W1, AUC, x (as in "class x difficulty"), arrows, minus signs.
- Hard line breaks inside paragraphs do not matter (pandoc joins them); wrap at about 90
  characters.

## Numbers: same values, French format

- Decimal comma: 0.046 -> 0,046; 1.6 -> 1,6; 89.1% -> 89,1 %.
- Percent with a space: 94% -> 94 % (a plain space is fine; it is fixed afterwards).
- Thousands: 421,642 -> 421 642; 1,000 -> 1 000; 50,000 -> 50 000.
- Intervals: [+0.024, +0.071] -> [+0,024 ; +0,071]. Ranges "0.8-2.2" -> "0,8-2,2".
- Keep every number that is written in digits in digits, and every number written in
  words in words ("four to five times" -> "quatre à cinq fois"; "18 of 18" -> "18 sur 18").
  Do not compute, round or add any number.
- Dates: "28 October" -> "28 octobre"; "2 Nov" -> "2 novembre".

## Glossary (use these; they match the defence slides)

| English | French |
| --- | --- |
| machine unlearning, unlearning | désapprentissage (machine) |
| forget set | forget set (kept in English, no italics) |
| retained set, retain set, D \ F | ensemble conservé |
| retained accuracy | précision sur l'ensemble conservé |
| retraining, retrain (noun), retrained model | réentraînement, un réentraînement, modèle réentraîné |
| retrain-vs-retrain | réentraînement contre réentraînement |
| oracle | oracle |
| noise floor | plancher de bruit (x noise floors -> x planchers de bruit) |
| original model, untouched model | modèle original, modèle non modifié |
| fine-tuning | fine-tuning (le fine-tuning) |
| NegGrad+, SCRUB, SSD, Newton removal | NegGrad+, SCRUB, SSD, suppression de Newton |
| matched-reference stopping (MRS) | arrêt par références appariées (MRS) |
| indicator, signed gap g | indicateur, écart signé g |
| matched on class / class x difficulty | apparié par classe / par classe x difficulté |
| stratum, strata | strate, strates |
| band epsilon | bande epsilon |
| drift guard, utility guard | garde-fou de dérive, garde-fou d'utilité |
| hard cap, the 2x cap | plafond, le plafond à 2x |
| check (the controller's check every 50 steps) | vérification |
| checkpoint | point de contrôle |
| rewind | retour arrière (revenir au point de contrôle) |
| overshoot | sur-oubli |
| step, pass, example pass | pas, passage, passage d'exemple |
| seed | graine |
| run, runs | run, runs (as in the slides) |
| transferred budget, fixed budget | budget transféré, budget fixe |
| dev condition | condition dev |
| condition, cell | condition, cellule |
| random / atypical forget set | forget set aléatoire / atypique |
| unseen conditions (not seen at the freeze) | conditions non vues (au gel) |
| membership inference | inférence d'appartenance |
| likelihood-ratio test (LRT) | test du rapport de vraisemblance (LRT) |
| population (loss) attack | attaque de population (sur les pertes) |
| ensemble (of models) | ensemble de modèles |
| pre-registered, success criterion | pré-enregistré, critère de succès |
| frozen protocol, the freeze | protocole gelé, le gel |
| decision record, decision 0016 | décision, décision 0016 |
| sensitivity analysis | analyse de sensibilité |
| exploratory, post hoc | exploratoire, post hoc |
| research question RQ1, hypothesis H7a | question de recherche RQ1, hypothèse H7a |
| supported / not supported | étayée / non étayée |
| met / not met (criterion) | atteint / non atteint |
| wall-clock (time) | temps écoulé |
| example-bootstrap interval | intervalle bootstrap sur les exemples |
| Clopper-Pearson interval | intervalle de Clopper-Pearson |
| loss | perte |
| logistic regression | régression logistique |
| weight decay, learning rate | weight decay, taux d'apprentissage |
| summary (results/summary/*.md) | résumé |
| timing laptop | portable de mesure |
| appendix A | annexe A |

Never write "garanti", "certifié" or "conforme" about a neural network unless the English
says the corresponding word in a negation (e.g. "No result is a formal guarantee of
forgetting" -> "Aucun résultat n'est une garantie formelle d'oubli").

## Check before you finish

Run, from /home/claude/tmp/report:

    python3 check_fr.py build/chunks/en_N.md build/fr/fr_N.md

It compares the multiset of digit runs, code spans, headings, table rows and cells, image
paths and bold spans. Fix every difference it reports until it prints OK; if a difference
is intended (it should almost never be), say which and why in your final reply. Then
reread your French once against the English for meaning, especially verdicts, negations
and hedges.

Reply with: the output file path, the checker's final output, and any term you were
unsure of (one line each). Do not paste the translation into your reply.
