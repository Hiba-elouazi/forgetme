---
title: "ForgetMe : quand arrêter le désapprentissage"
subtitle: "Une règle d'arrêt sans réentraînement, auditée contre des oracles de réentraînement"
author: [Hiba El Ouazi, Nourhane Elhouari]
lang: fr-FR
---

# Résumé {-}


Les méthodes de désapprentissage approché sont itératives, et le moment de les arrêter est
généralement réglé par rapport à un modèle réentraîné, c'est-à-dire l'oracle même qu'elles
sont censées éviter. Nous étudions cette question sur un banc d'essai assez petit pour
permettre un réentraînement dans chaque condition. Il utilise Fashion-MNIST, un CNN de
421 642 paramètres et une régression logistique L2, le tout sur des CPU (deux portables et
un conteneur dans le cloud).
Chaque valeur de similarité est rapportée à la distance entre deux modèles réentraînés (le
plancher de bruit), et le protocole, les hypothèses et le critère de succès ont été gelés
avant les runs confirmatoires.

**Méthodes face au réentraînement.** Pour une suppression aléatoire de 1 %, NegGrad+
termine à 1,6 plancher de bruit du réentraînement sur la distribution des pertes du forget
set (0,8-2,2 selon les graines). Sur des ensembles de 16 modèles, un test du rapport de
vraisemblance par exemple le distingue encore du réentraînement (+0,046 [+0,024 ; +0,071]),
de même qu'une attaque de population sur les pertes appliquée aux mêmes modèles
(+0,021 [+0,013 ; +0,029] d'AUC) ; aucune méthode n'atteint le réentraînement selon l'un ou
l'autre test. À 5 % et 10 %, avec des budgets réglés à 1 %, les méthodes restent en moyenne
à 14-29 planchers de distance, contre 16-32 pour le modèle non modifié, et SCRUB tel que réglé
diverge dans 12 runs sur 12. Sur des suppressions atypiques, le modèle non modifié est
quatre à cinq fois plus loin du réentraînement que sur des suppressions aléatoires de même
taille en distance absolue (1,3 à 3,3 fois en planchers de bruit), et chaque méthode laisse davantage de traces.

**Une règle d'arrêt sans réentraînement.** L'arrêt par références appariées (MRS) compare
les pertes du forget set à celles d'exemples jamais vus de la même classe et de la même
difficulté. Son critère pré-enregistré n'est **pas atteint**, ni à 1 %, ni sur l'ensemble
des six conditions, ni sur les quatre conditions non vues au gel. Sur ces dernières, MRS
appliqué à NegGrad+ récupère 89 % de l'amélioration de l'oracle, mais pour 19,2 % d'un
réentraînement contre 8,3 % pour le budget transféré. L'indicateur place 18 modèles non
modifiés sur 18 du côté des membres, et 34 tirages réentraînés sur 36 dans sa bande selon
une règle fixée après avoir vu les données (28 sur 36 sinon). L'appariement sur la
difficulté était nécessaire : sans lui, MRS arrête chaque run atypique non vu dès sa
première vérification.

**Un contrôle positif.** Pour la régression logistique, un pas de Newton comble en moyenne
89-96 % de la distance à l'optimum exact réentraîné (83,5 % sur la pire graine), pour 2,2-12,5 % d'un réentraînement par requête
une fois la hessienne précalculée, laquelle coûte environ un réentraînement.

Aucun résultat n'est une garantie formelle d'oubli pour un réseau de neurones.

# 1. Introduction


## Le problème

Une requête de suppression exige qu'un modèle entraîné se comporte comme si certains
exemples d'entraînement n'avaient jamais été vus. La réponse de référence consiste à
réentraîner sans eux, ce qui est exact par construction et trop coûteux pour être répété à
chaque requête. Les méthodes de désapprentissage approché (fine-tuning sur les données
conservées, montée de gradient sur le forget set comme dans NegGrad+, schémas
enseignant-élève comme dans SCRUB) coûtent une petite fraction d'un réentraînement, mais
savoir si elles atteignent le comportement du modèle réentraîné est une question empirique,
et la réponse dépend d'un choix que toute méthode itérative laisse ouvert : **quand
s'arrêter**.

S'arrêter trop tôt laisse le forget set ressembler à des données d'entraînement ; s'arrêter
trop tard provoque un sur-oubli, et le forget set paraît alors moins familier qu'il ne le
serait pour un modèle réentraîné, ce qui constitue en soi un signal d'appartenance. Dans
les évaluations publiées, le nombre de pas est réglé par rapport à un modèle réentraîné,
l'oracle même que le désapprentissage est censé éviter. Hayes et al. (2024) montrent que
les critères d'arrêt par exemple échouent et que les attaques d'appartenance au niveau de
la population surestiment l'oubli, et Mavrothalassitis et al. (2025) désignent l'absence
de « critère d'arrêt » comme l'une des raisons de l'échec des méthodes fondées sur la
montée de gradient. SCRUB+R (Kurmanji et al. 2023) évite l'oracle en revenant, après un
run complet, au point de contrôle dont l'erreur sur le forget set est la plus proche de
l'erreur sur des exemples mis de côté des mêmes classes. Un praticien qui ne peut pas
réentraîner a besoin d'une règle qui décide en ligne, à partir des données dont il
dispose.

## Ce que nous faisons

Nous étudions la question dans un cadre où le réentraînement est abordable, afin que
chaque décision puisse être auditée contre des oracles : Fashion-MNIST, un petit CNN
(421 642 paramètres) et une régression logistique L2, sur des CPU de portables. Chaque
modèle désappris est comparé à des modèles réentraînés à partir de nouvelles graines, et
chaque valeur de similarité est présentée à côté du plancher de bruit réentraînement contre
réentraînement, car deux réentraînements ne sont pas non plus identiques. Le protocole, les
hypothèses et le critère de succès ont été fixés par écrit avant les runs confirmatoires
(`docs/protocol.md`) ; toute règle modifiée après une mesure est consignée et signalée
(décisions 0004-0020).

Sur ce banc d'essai, nous proposons et testons l'**arrêt par références appariées (MRS)**.
À chaque vérification, les pertes du modèle en cours de désapprentissage sur le forget set
sont comparées à ses pertes sur des exemples de calibration jamais vus (H_cal) de la même
classe et du même quintile de difficulté ; l'AUC stratifiée de cette comparaison est
l'écart g. Le run s'arrête dès que |g| est resté dans une bande de tolérance pendant deux
vérifications consécutives, revient au point de contrôle ayant le plus petit |g| en cas de
sur-oubli, et fait de même si la précision sur un échantillon sonde de l'ensemble conservé
baisse de plus d'un point ou si les pertes de référence dérivent trop. La bande et le
garde-fou de dérive sont calibrés une seule fois, sur une condition de développement ; rien
dans la règle n'utilise un modèle réentraîné au déploiement.

## Contribution et périmètre

1. **Une règle d'arrêt indépendante de la méthode, en ligne et validée contre des oracles.**
   MRS étend l'idée de SCRUB+R, à savoir une référence mise de côté appariée par classe à
   la place d'un modèle réentraîné, d'un retour arrière après un run complet d'une seule
   méthode à une règle en ligne pour plusieurs méthodes. Des règles d'arrêt ou de sélection
   sans réentraînement existent aussi, chacune liée à sa propre méthode ou à son propre
   cadre : MU-Mis (Cheng et al., ICLR 2026) et PURGE (2026) arrêtent l'optimisation de
   leurs propres objectifs, MASC (2026) fait de même pour les modèles de langage, et UnAct
   (2026) sélectionne hors ligne un point de fonctionnement pour la suppression de classes,
   cas où l'on sait que la précision d'un modèle réentraîné sur le forget set est nulle.
   Des références mises de côté ont été utilisées comme *objectifs* de désapprentissage
   (Reference-Guided MU, Mirlach et al. 2026 ; RAUL, Khosrowshahli et al. 2026), et un
   test de rangs contre des sondes jamais apprises comme *filtre post hoc* de modèles de
   langage achevés (Yang & Yeung 2026). À notre connaissance, après examen des articles
   citant SCRUB, Hayes et al. et Zhao et al. (`docs/literature/novelty-check.md`), MRS est
   la première règle qui combine quatre propriétés : une seule règle pour plusieurs
   méthodes itératives (fine-tuning, NegGrad+, SCRUB tel que réglé) ; une décision en
   ligne, sans modèle réentraîné au déploiement ; des références jamais vues, appariées par
   classe et par difficulté, comparées au moyen d'une AUC stratifiée plutôt que d'une
   erreur agrégée unique ; et chaque arrêt audité par rapport à des oracles de
   réentraînement, sur un banc d'essai assez petit pour réentraîner dans chaque condition.
   Une règle d'arrêt sans réentraînement n'est pas nouvelle en soi ; c'est sur cette
   combinaison que porte notre affirmation.
2. **Une comparaison auditée par oracle à petite échelle.** Le fine-tuning, NegGrad+ et
   SCRUB face au réentraînement sur des forget sets aléatoires et atypiques de 1-10 %, avec
   des tests d'appartenance sur ensembles de modèles, au niveau de la population et par
   exemple, appliqués aux mêmes modèles (E4), des coûts comptés en passages d'exemple et
   en secondes, et la comparaison à 1 % répliquée sur trois machines.
3. **Un contrôle positif.** Pour la régression logistique L2, un pas de Newton depuis
   l'optimum original est comparé à l'optimum exact réentraîné, ce qui montre que le
   pipeline reconnaît un désapprentissage quasi exact lorsqu'il se produit.

Aucun résultat présenté ici n'est une garantie formelle d'oubli pour le CNN, et aucune
affirmation de conformité légale n'est faite (section 6).

## Ce que nous observons

- **Méthodes face au réentraînement à 1 % aléatoire** (E1, portable de mesure, 3 graines ;
  la métrique principale, W1 de log(1 + loss) sur le forget set, exprimée comme l'excès
  par rapport à un second réentraînement avec un intervalle bootstrap apparié) : sur
  aucune des trois graines, NegGrad+ n'est mesurablement plus éloigné du réentraînement
  qu'un second réentraînement (excès +0,009, -0,004, +0,014, chaque intervalle
  contenant 0), pour 7,8 % des passages d'un réentraînement. Cela dépend des poids : sur
  la machine cloud, l'intervalle du W1 brut de NegGrad+ contenait 0 pour une graine sur
  trois. Le fine-tuning reste mesurablement éloigné sur chaque graine, et SCRUB tel que
  réglé atteint le niveau du bruit sur une graine, celle où il perd le plus de précision
  sur l'ensemble conservé (2,65 points). Le classement NegGrad+ < SCRUB < fine-tuning est le
  même sur trois machines, chacune par rapport à son propre plancher de bruit.
- **Le signal d'appartenance à 1 % est faible.** L'AUC des pertes du modèle original sur
  le forget set est de 0,517-0,545 contre 0,501-0,530 pour le modèle réentraîné, si bien
  que le jalon G1, tel que rédigé, a échoué sur chaque machine ; la statistique
  reformulée de part de queue (décision 0005, post hoc) les sépare sur chaque graine. Les
  petites requêtes de suppression sont difficiles à auditer avec l'attaque de population
  d'un seul modèle ; en moyenne sur les ensembles de 16 modèles d'E4, la même attaque
  sépare chaque méthode du réentraînement (`e4_ensembles_population.md`).
- **Proche en moyenne ne veut pas dire oublié** (E4, 16 modèles par côté, 8 contre 8,
  cloud). Un test du rapport de vraisemblance par exemple détecte encore NegGrad+ sur le
  forget set : précision de 0,556 à 1 % aléatoire et de 0,636 à 1 % atypique, contre 0,510
  et 0,503 pour des modèles réentraînés comparés entre eux (excès apparié
  +0,046 [+0,024 ; +0,071] et +0,133 [+0,108 ; +0,159]), bien que NegGrad+ soit à
  l'intérieur du plancher de bruit à modèle unique ci-dessus. La proximité d'un seul modèle
  au réentraînement, au niveau de la population, ne suffit pas, ce qui justifie l'audit
  contre des oracles de réentraînement. Aucune méthode n'atteint le réentraînement exemple
  par exemple ; par rapport au modèle original sur les mêmes points, NegGrad+ en retire une
  part mesurable (environ 40 % de l'excès du modèle original), le fine-tuning et SCRUB
  rien de mesurable en aléatoire (`e4_intervals.md`).
- **Au-delà de 1 %, aucune méthode ne s'approche du réentraînement avec son budget
  transféré** (E2, cinq cellules, portable de mesure). À 5 % aléatoire, NegGrad+ laisse la
  distance principale à 0,083 contre 0,095 pour le modèle original, avec un plancher de
  bruit de 0,006 (14,3 et 16,4 planchers, `e2_grid.md`) ; les budgets réglés à
  1 % sont des nombres fixes de pas, si bien que chaque exemple du forget set est vu 15 et
  7,5 fois à 5 % et 10 %, au lieu de 75. SCRUB tel que réglé a divergé dans chaque run à
  5 % et 10 % (décision 0015). Sur les forget sets atypiques, le modèle original est 4-5
  fois plus loin du réentraînement que sur des forget sets aléatoires de même taille
  (`e2_grid.md`).
- **Le contrôle positif fonctionne, et son coût croît avec la requête.** La suppression de
  Newton comble 96,4 % de la distance à l'optimum exact à 1 %, 93,0 % à 5 % et 88,6 % à
  10 % ; une requête coûte 2,2 %, 6,5 % et 12,5 % d'un réentraînement en FLOPs, et plus
  qu'un réentraînement une fois comptée la hessienne sur toutes les données dont elle a
  besoin (103-124 %), comme le prévoyait RQ5 (E3, décision 0014).
- **MRS n'atteint pas son critère pré-enregistré à 1 %** (E5, 1 % aléatoire et atypique,
  6 runs par méthode) : avec la variante principale, il comble 59 % de l'écart entre budget
  fixe et oracle pour le fine-tuning, mais pour plus de calcul que le budget fixe, et
  termine plus loin du réentraînement que le budget fixe pour NegGrad+ (-295 %, -370 %
  avant la décision 0020) et SCRUB (-179 %). Le garde-fou d'utilité met fin aux 6 runs de
  SCRUB et à 4 des 6 runs de NegGrad+, avant qu'ils ne se soient beaucoup éloignés du
  modèle original ; le fine-tuning va jusqu'au plafond dans 5 runs sur 6. **Sur les quatre
  conditions non vues au gel, le critère n'est pas atteint non plus**
  (`e5_unseen_conditions.md`) : NegGrad+ récupère 89,1 % (86,7 % avant 0020) de
  l'amélioration de l'oracle, mais pour plus de calcul que son budget transféré, trop
  court (19,2 % (18,9 %) contre 8,3 % d'un réentraînement), le fine-tuning n'a presque
  rien à combler, et SCRUB a divergé. L'appariement sur la difficulté se comporte comme
  prévu (H7d) : sans lui, MRS arrête chaque run atypique dès sa première vérification. Ce
  résultat est présenté comme un résultat négatif, avec la calibration et la validité de
  l'indicateur mesurées (section 5.3).

## Plan

La section 2 situe MRS par rapport aux travaux ci-dessus ; la section 3 décrit les
modèles, les méthodes, la comptabilité des coûts et le contrôleur ; la section 4, le
protocole d'évaluation et le plancher de bruit ; la section 5, les résultats
(confidentialité et utilité, coût, validation de MRS) ; la section 6, les limites ; la
section 7 conclut, avec chaque hypothèse pré-enregistrée et son verdict. L'annexe A
indique la provenance de chaque nombre et la manière de le reconstruire ; l'annexe B liste
les décisions.

# 2. Travaux connexes

Le mode de lecture de chaque article est indiqué, d'après l'analyse de nouveauté et la
lecture intégrale du 29 octobre (`docs/literature/novelty-check.md`) ; les citations sont
celles qui ont été vérifiées sur les textes :
- (a) lu à partir de son seul résumé : MASC, HAMU, CUD et l'étude sur la mémorisation ;
- (n) la règle d'arrêt de MU-Mis telle que décrite par une page de notes tierce ;
- (p) cité d'après la proposition, non relu pour cette section : Hayes et al., Georgiev et al.,
  Carlini et al., Zhao et al. ;
- (c) cité d'après l'analyse de nouveauté, non relu pour cette section : Watson et al.

Tous les autres articles ont été lus intégralement.

## Évaluer le désapprentissage approché par rapport au réentraînement

Le réentraînement sans le forget set est la référence à laquelle on mesure les méthodes
approchées, et cette mesure est plus difficile qu'il n'y paraît.

- **Hayes et al. (2024)** (p) montrent que les attaques d'appartenance au niveau de la
  population surestiment l'oubli, que les critères d'arrêt définis exemple par exemple
  échouent, et qu'un audit équitable exige des tests exemple par exemple face à des modèles
  réentraînés (U-LiRA).
- **Georgiev et al. (2024)** (p) comparent exemple par exemple des ensembles de modèles
  désappris et réentraînés à travers leurs marges (KLoM). Notre E4 utilise une version
  gaussienne (« lite ») de KLoM et un test du rapport de vraisemblance leave-one-out à taille
  appariée, dans l'esprit de U-LiRA et de Carlini et al. (2022) (p).
- **Mavrothalassitis et al. (2025)** constatent que les méthodes par montée de gradient
  échouent à oublier, nomment le « stopping criterion » manquant, et avertissent que MNIST et
  Fashion-MNIST sont quasi dégénérés pour cette évaluation, car modèles originaux et
  réentraînés restent « too similar on forget points ». L'échec de notre jalon G1 est la
  même observation (section 6).
- Une **vérification** sans réentraînement a été proposée comme audit post hoc :
  - une estimation statistique d'appartenance de la part des caractéristiques du forget set
    qui ressemblent à des non-membres (SMI, Sun et al. 2026) ;
  - un test d'indépendance par demi-échantillons face à des références membres et non
    membres (Zhang et al. 2026) ;
  - un audit fondé sur des références, appliqué à plusieurs méthodes (RULER, Cosma & Finke
    2026).

  Aucune n'est utilisée pour décider quand s'arrêter.
- **Bancs d'essai face à des oracles.** D'Angelo et al. (2026) évaluent des méthodes par
  rapport à un modèle réentraîné « Gold » et relèvent « no clear strategy for hyperparameter
  selection ». Ye (2026) évalue le désapprentissage en finance sur 3 200 comparaisons
  appariées référence-oracle (dont 200 paires placebo) et soutient que « a model owner cannot
  locate the exact target without retraining ». C'est la position contraire à laquelle MRS
  est confronté, et la raison pour laquelle chaque arrêt MRS est ici validé par rapport à des
  oracles.

Nous suivons cette ligne : chaque modèle désappris est comparé à des modèles réentraînés à
partir de nouvelles graines ; chaque valeur de similarité figure à côté d'un plancher de
bruit réentraînement contre réentraînement ; l'appartenance est mesurée par des attaques de
population et par des tests exemple par exemple sur des ensembles de modèles, sur les mêmes
modèles.

## Quand s'arrêter : des règles qui se passent de l'oracle

| Travail | Cadre | Ce qui décide l'arrêt | Modèle réentraîné nécessaire au déploiement ? |
| --- | --- | --- | --- |
| SCRUB+R (Kurmanji et al. 2023) | classifieurs d'images, SCRUB | après le run complet, revenir à « the checkpoint where the forget error is closest to » l'erreur sur des exemples mis de côté des mêmes classes | non |
| MU-Mis (Cheng et al., ICLR 2026) (n) | classifieurs d'images, son propre objectif | la sensibilité d'un logit non ciblé remonte au-delà d'un ratio de sa valeur initiale | non |
| PURGE (Jawandhia et al. 2026) | oubli de classe, sa propre méthode projetée | un budget de perte sur l'ensemble conservé et une cible de précision sur le forget set | non |
| MASC (2026) (a) | modèles de langage, son propre objectif de marge | l'écart de logits sur les tokens à oublier est faible sur suffisamment de positions | non |
| UnAct (Muizz et al. 2026) | suppression de classe, trois méthodes | sélection hors ligne d'un point de fonctionnement sur une grille | non, car on sait que la précision du modèle réentraîné sur une classe supprimée vaut 0 |
| HAMU (2026) (a) | images et texte, optimisation sous contraintes | pas une règle d'arrêt : une similarité forget-conservé signale quand « stopping should be considered » | – |
| **MRS (ce travail)** | **classifieur d'images ; fine-tuning, NegGrad+, SCRUB tel que réglé** | **en ligne : l'AUC stratifiée des pertes sur le forget set face à des références jamais vues, appariées par classe et par difficulté, reste dans une tolérance issue d'un test de permutation pendant deux vérifications** | **non (la bande et le garde-fou de dérive sont calibrés une seule fois sur une condition dev qui en utilise un) ; chaque arrêt est audité par rapport au réentraînement** |

SCRUB+R est l'antériorité la plus proche : il utilisait déjà une référence mise de côté,
appariée par classe, sans réentraînement, pour choisir un point de contrôle. MRS étend cette
idée de cinq façons :

- il décide en ligne plutôt qu'après un run complet ;
- il compare des distributions de pertes individuelles (une AUC stratifiée) plutôt qu'une
  erreur agrégée unique ;
- il apparie sur la difficulté en plus de la classe ;
- sa tolérance provient d'un test de permutation et doit tenir pendant deux vérifications ;
- une seule règle sert trois méthodes : le fine-tuning, NegGrad+ et SCRUB tel que réglé (pas
  son mécanisme max-min, 0013). Au-delà de 1 %, SCRUB a divergé ; la règle y a donc été
  éprouvée sur deux méthodes.

MU-Mis, PURGE et MASC arrêtent leurs propres objectifs ; HAMU fournit un signal, pas une
règle ; UnAct repose sur la suppression de classe, où la cible est connue. **Une règle d'arrêt
sans réentraînement n'est donc pas nouvelle en soi ; c'est la combinaison que nous
revendiquons** (section 1).

## Des références mises de côté comme objectifs

Deux méthodes récentes orientent l'entraînement vers ce à quoi ressemblent des données
jamais vues, au lieu de s'en servir pour s'arrêter :

- **Reference-Guided MU** (Mirlach, Laguna & Vogt 2026) distille les prédictions sur un
  batch du forget set vers celles d'un batch mis de côté apparié par classe, pendant un
  nombre fixe d'époques.
- **RAUL** (Khosrowshahli et al. 2026) aligne les prédictions sur le forget set avec une
  distribution de référence (uniforme, ou la prédiction moyenne sur des données mises de
  côté).

Toutes deux partagent la cible de MRS, des exemples du forget set qui se comportent comme des
exemples non vus, mais aucune n'apparie sur la difficulté ni ne décide quand s'arrêter. MRS
pourrait arrêter l'une comme l'autre ; ce serait une quatrième méthode pour la règle, laissée
à des travaux futurs.

Une troisième voie se passe entièrement d'arrêt : Dine & Furon (2026) corrigent les logits
sous forme close à partir de proxys conditionnels à la classe, ce qui « requires no rewind
or stopping criterion ».

## Tests de rang et ce que permettent les petites requêtes

Yang & Yeung (2026) passent au crible des modèles de langage déjà entraînés au moyen d'un
test unilatéral de Mann-Whitney face à des sondes jamais apprises du même type. Il s'agit de
la même famille de statistiques que l'écart de MRS, utilisée post hoc plutôt qu'en ligne.
Leur Proposition 1 borne ce qu'un test de rang unilatéral exact avec correction de Holm sur
plusieurs candidats peut rejeter (« the smallest attainable p-value is 1/C(m+n, m) ») ; selon
leurs termes, « the constraint is combinatorial rather than statistical », et pour
m = n = 40 elle est « satisfied by a wide margin ». Elle est apparentée, sans s'y confondre,
à la limite que nous mesurons sur les petits forget sets, qui tient à la puissance
statistique : avec 50 exemples dans le forget set, l'étude dev a distingué du réentraînement
42 % des modèles originaux (décision 0007), et H7a 17-30 % sur des forget sets aléatoires (`h7a_calibration.md`).

## Difficulté, mémorisation et références appariées

- **Watson et al. (2022)** (c) calibrent les scores d'appartenance par la difficulté de
  chaque exemple et montrent que cela réduit surtout les faux positifs : sous un score non
  calibré, les exemples faciles jamais vus ressemblent à des membres. Les strates de
  difficulté de MRS appliquent la même idée du côté des références, et H7d la teste.
- **Zhao et al. (2024, RUM)** (p) montrent que le désapprentissage est plus difficile pour
  les exemples mémorisés et partitionnent le forget set en conséquence. Nos forget sets
  atypiques sont tirés parmi les exemples les plus difficiles pour la même raison.
- **Ravikumar et al. (2026)** constatent que la perte finale d'un échantillon sous un seul
  modèle est faiblement corrélée aux scores de mémorisation sur CIFAR-100 (0,17), plus
  fortement sur ImageNet (0,49). Notre proxy de difficulté est au contraire obtenu par
  ajustement croisé (cross-fitting) : chaque exemple est noté par un modèle qui ne l'a pas
  vu. Il reste un proxy, et nous ne lui attribuons rien de plus.
- **CheckMIABench (Wang et al. 2026)** soutient que les distributions des membres et des
  non-membres doivent correspondre pour qu'un test d'appartenance ait un sens. C'est ce qui
  justifie, en premier lieu, d'apparier les références.
- **Contexte sur la mémorisation et le désapprentissage :** une métrique de difficulté
  fondée sur les circuits pour les modèles de langage (CUD, 2026) (a) et une étude de la
  façon dont la mémorisation façonne le désapprentissage (Lee et al. 2026) (a). Aucune des deux ne
  propose de règle d'arrêt.

## Ce qui est nouveau ici, en une phrase

À notre connaissance, MRS est la première règle d'arrêt qui combine quatre propriétés :

1. une seule règle pour plusieurs méthodes itératives (fine-tuning, NegGrad+, SCRUB tel que
   réglé) ;
2. une décision en ligne, sans modèle réentraîné au déploiement ;
3. des références jamais vues, appariées par classe et par difficulté, comparées au moyen
   d'une AUC stratifiée plutôt que d'une erreur agrégée unique ;
4. chaque arrêt audité par rapport à des oracles de réentraînement, sur un banc d'essai assez
   petit pour réentraîner pour chaque condition.

Son critère de succès pré-enregistré n'a pas été atteint, et les raisons en sont exposées
(section 5.3).

# 3. Méthodes


## Modèles

**CNN.** Deux convolutions 3x3 avec un padding de 1 (32 et 64 canaux), chacune suivie d'une
ReLU et d'un max-pooling 2x2, une couche dense de 128 unités et une sortie à 10 classes :
421 642 paramètres. SGD avec momentum 0,9, batch de 128, weight decay 5e-4, un calendrier
cosinus sur 20 époques, sans augmentation ni dropout, afin que les exemples d'entraînement
soient mémorisés de façon mesurable. 20 époques est le plus petit nombre qui dépasse 99,5 %
de précision d'entraînement (99,55-99,75 % sur les graines 0-2) ; la précision sur les
données mises de côté est la même à 15, 20, 25 et 30 époques (92,7-93,0 % sur H_cal), donc
les époques supplémentaires ajoutent de la mémorisation, pas de la généralisation (décision
0004). L'entraînement est initialisé par graine et reproductible au bit près sur une machine
et un nombre de threads donnés ; chaque modèle réentraîné utilise une nouvelle graine
dérivée, il constitue donc un tirage indépendant issu du réentraînement.

**Régression logistique (volet convexe).** Multinomiale, sur des images réduites à 14x14 par
average pooling plus une entrée constante, 1 970 paramètres, avec une entropie croisée
sommée et une pénalité L2 de 1,0 sur tous les paramètres, biais compris ; sans pénalité sur
les biais, la hessienne du softmax est singulière. Les modèles originaux et les modèles
réentraînés sont ajustés jusqu'à l'optimum unique : L-BFGS, puis des pas de Newton avec
backtracking jusqu'à une norme du gradient inférieure à 1e-8. La méthode de Newton non
amortie divergeait aux faibles pénalités (norme du gradient 3,7e5 pour l2 = 1e-3), d'où le
backtracking des pas.

## Méthodes de désapprentissage

Toutes les méthodes itératives partagent une même boucle : le modèle d'entrée est copié,
jamais modifié ; les batchs proviennent de permutations initialisées par graine ; tous les
K = 50 pas, la boucle enregistre un point de contrôle et, si un moniteur d'arrêt est
attaché, lui demande s'il faut continuer, s'arrêter ou revenir en arrière ; chaque passage
est comptabilisé. Un pas correspond à un mini-batch de 128 exemples de l'ensemble conservé
(NegGrad+ ajoute un batch du forget set par pas).

- **Réentraînement** (exact ; l'oracle) : entraînement à partir de zéro sur D \ F avec une
  nouvelle graine.
- **Fine-tuning** : SGD sur les seuls batchs de l'ensemble conservé ; repose sur l'oubli
  catastrophique.
- **NegGrad+** (Kurmanji et al. 2023) : minimise beta · CE(retain) − (1 − beta) · CE(forget).
- **SCRUB** (Kurmanji et al. 2023) : un étudiant initialisé à partir du modèle original
  s'éloigne de l'enseignant gelé sur les batchs du forget set (max-steps : un passage complet
  sur F au début de chacune des `max_epochs` premières époques) et reste proche de lui tout
  en ajustant les étiquettes sur les batchs de l'ensemble conservé (min-steps) ; distillation
  à température 4 avec alpha 0,001 et gamma 0,99, les valeurs par défaut des auteurs. Vérifié
  par rapport au code des auteurs : à batchs identiques, nos mises à jour concordent avec les
  leurs à 1e-6 près (décision 0013). Le premier passage max a lieu alors que l'étudiant est
  encore égal à l'enseignant, là où le gradient de la KL est nul ; ainsi, avec une époque max
  (notre réglage retenu) et un forget set de 1 %, SCRUB n'effectue aucun max-step effectif et
  se comporte comme un fine-tuning régularisé par distillation. Avec des forget sets plus
  grands, le passage est plus long et amplifie d'environ six fois par batch une KL de l'ordre
  de la précision flottante : à 5 % et 10 %, il diverge vers des poids NaN en 16-18 batchs
  (décision 0015). Les réglages comportant des max-steps effectifs perdaient plus de 1 point
  de précision sur l'ensemble conservé dans la condition dev. Avec la configuration propre
  des auteurs (lr 5e-4, batchs 512 / 256, 3 époques), SCRUB ne bouge pas sur notre condition
  dev (W1 0,235, comme pour le modèle original).
- **SSD**, Selective Synaptic Dampening (Foster et al. 2024), la méthode facultative
  (décision 0018), ajoutée après que le jalon G3 a été atteint en avance, en vertu de la
  clause de la proposition et après que les résultats principaux ont été vus. Pas
  d'entraînement : deux passages d'importance donnent, pour chaque poids, la moyenne sur les
  mini-batchs du carré du gradient de l'entropie croisée moyenne du batch, sur D = R + F et
  sur F. Un poids dont l'importance sur le forget set dépasse alpha fois son importance sur
  les données complètes est multiplié par min(1, lam x imp_D / imp_F), de sorte que les
  poids ne peuvent que diminuer. Vérifié bit à bit par rapport au code des auteurs sur des
  données synthétiques. SSD prend une seule décision, pas une séquence, donc MRS ne
  s'applique pas : SSD est hors de E5 et du critère.
- **Suppression de Newton** (volet convexe ; Guo et al. 2020, sans perturbation de la
  perte) : un pas de Newton sur l'objectif de l'ensemble conservé à partir de l'optimum
  original, la hessienne de l'ensemble conservé étant obtenue comme la hessienne précalculée
  sur les données complètes moins celle du forget set. Il comble 93,9-97,9 % de la distance
  à l'optimum exact réentraîné et réduit de 22-34x la norme du gradient sur l'ensemble
  conservé pour un forget set aléatoire de 1 % ; la suppression d'un seul exemple est quasi
  exacte (plus de 100x), comme on l'attend d'un pas du second ordre.

**Réglage.** Chaque méthode a été réglée une seule fois, sur une condition dev (1 % aléatoire
sous sa propre graine) où le modèle réentraîné peut être utilisé : chaque point de contrôle
de 21 réglages a été évalué, et l'on a retenu le réglage et le budget ayant la plus petite
distance W1 au modèle réentraîné, sous réserve de perdre au plus 1 point de précision sur
l'ensemble conservé (décision 0006). Le résultat est gelé et transféré sans modification à
chaque condition : fine-tuning lr 0,01 pendant 450 pas ; NegGrad+ lr 0,01, beta 0,95,
300 pas ; SCRUB lr 0,02, une époque max, 774 pas (réglé à nouveau après une correction de
son passage max, décision 0013 ; quasi-égalité avec 550 pas sur une courbe bruitée). Au taux
d'apprentissage des auteurs (5e-4), SCRUB ne bougeait pas à cette échelle.

SSD a été réglé de la même façon sur sa propre grille (alpha 1-50 x lam 0,1-1, 18 réglages,
fixée avant tout run de SSD ; décision 0018) : alpha 2, lam 1, ce qui comble 35 % de la
distance du modèle original à l'oracle dev au-dessus du plancher de bruit, à 0,0006 en deçà
de la limite de 1 point. Ce réglage s'écarte de celui des auteurs (alpha 10, lam 1), qui fait
à peine bouger le modèle sur des exemples aléatoires (0,0914 contre 0,0932 pour le modèle
original). Sur les forget sets atypiques, le même alpha sélectionne 38-62 % des poids au lieu
d'environ 6 %, car les gradients des exemples atypiques sont plus grands que la moyenne, et
le modèle s'effondre : un échec de transfert du réglage retenu, comme celui de SCRUB à
5-10 %.

## Comptabilisation du coût

Le calcul est compté en passages d'exemple : un passage avant-arrière d'un exemple compte 1 ;
un passage avant seul (une sortie de l'enseignant dans SCRUB, une vérification du moniteur,
une évaluation à l'intérieur de la boucle) compte 1/3, puisqu'un passage arrière coûte
environ deux passages avant. La régression logistique rapporte plutôt des FLOP, car son coût
est dominé par la hessienne (213 GFLOP pour la hessienne sur les données complètes,
construite une fois par modèle original ; 4,7 GFLOP par requête de suppression). Les coûts
sont exprimés relativement au réentraînement avec la même graine, ce qui les rend
indépendants du matériel : pour 1 % aléatoire, les budgets transférés coûtent 5,8 %
(fine-tuning), 7,8 % (NegGrad+) et 13,4 % (SCRUB à ses 774 pas réglés à nouveau, décision
0013) d'un réentraînement. Les deux passages d'importance de SSD coûtent |D| + |F| passages
d'exemple, soit 5,1 %, 5,5 % et 6,1 % d'un réentraînement à 1 %, 5 % et 10 % ; le passage
sur les données complètes ne dépend pas de la requête, donc un déploiement pourrait le
calculer une fois par modèle original, comme la hessienne de la suppression de Newton, et
une requête coûterait alors 0,05-0,56 % (décision 0018). Le temps écoulé est la médiane de
trois runs de désapprentissage répétés, à nombre de threads fixé, sur un seul portable. Le
pic mémoire est la plus grande mémoire résidente (sous Windows : working set) pendant la
tâche elle-même, échantillonnée toutes les 10 ms, et exact chaque fois que la tâche établit
un nouveau pic pour le processus ; la mémoire résidente au début de la tâche est rapportée à
côté, de sorte que l'on peut lire directement la mémoire ajoutée par la tâche elle-même. Un
pic mesuré sur toute la durée de vie du processus attribuerait à chaque tâche postérieure à
la plus lourde la mémoire de cette dernière, puisque le runner exécute toutes les tâches
dans un seul processus. tracemalloc, que la proposition mentionne, n'est pas utilisé : il ne
voit pas les tenseurs torch et il ralentit le code chronométré.

## Le contrôleur MRS

L'arrêt par références appariées transforme l'écart signé g_t de l'indicateur (section sur
l'indicateur : exemples du forget set face à des exemples de H_cal jamais vus, appariés par
classe, ou par classe et quintile de difficulté, notés par le modèle courant) en une
décision à chaque vérification. Les règles (proposition 7.3, décisions 0008 et 0009) :

1. S'arrêter quand |g_t| ≤ epsilon à deux vérifications consécutives.
2. Si g_t < −epsilon (les exemples du forget set paraissent désormais pires que ceux jamais
   vus : sur-oubli), revenir au point de contrôle ayant le plus petit |g| jusque-là et
   s'arrêter.
3. Garde-fou de dérive : si la perte moyenne des références a augmenté de plus de delta_M
   au-dessus de celle du modèle original à deux vérifications consécutives, revenir en
   arrière et s'arrêter.
4. Garde-fou d'utilité : si la précision sur une sonde fixe de 1 000 exemples de l'ensemble
   conservé tombe de plus de 1 point sous celle du modèle original, revenir en arrière et
   s'arrêter. Jusqu'à la décision 0020, le code se déclenchait aussi pour une baisse
   d'exactement 1 point (10 exemples sur 1 000 ; l'arrondi flottant faisait que
   0,995 - 0,985 dépassait 0,01) ; ce défaut a été découvert et corrigé après que E2 et E5
   avaient été vus, 17 bras MRS sur 504 ont changé, le verdict du critère non, et les deux
   versions sont rapportées.
5. Plafond : deux fois le budget transféré.

**Calibration, sur la condition dev uniquement.** epsilon = max(tau à la première
vérification du run, \|g\| du modèle dev réentraîné pour cette variante), où tau est le
95e centile de \|g\| sous 1 000 permutations intra-strate, si bien que la bande se resserre
à mesure que les forget sets grandissent. delta_M est la plus grande dérive des références
qu'atteint un désapprentissage légitime sur la condition dev avant le meilleur point de
contrôle dev de chaque méthode : 0,0445 (0,0476 avant la correction de SCRUB, décision
0013). Sa première valeur, pré-enregistrée (deux fois la dérive entre le modèle original et
un modèle dev réentraîné, 0,0021), se déclenchait dès la première vérification dans la
totalité des 36 cas MRS du premier run E5, car un désapprentissage ordinaire déplace la
perte des références 5-20x plus ; elle a été remplacée après ce run, et le changement est
signalé (décision 0009).

**Une règle, deux usages.** La décision est une fonction pure de l'historique des
vérifications, et la même fonction s'exécute en ligne dans la boucle de désapprentissage et
hors ligne sur des trajectoires enregistrées, de sorte que les bras d'arrêt de E5 ne peuvent
pas diverger de ce qu'aurait fait le contrôleur en direct (testé : les retours arrière
restaurent les points de contrôle à l'identique au bit près, et la relecture hors ligne
concorde avec le run en ligne).

## Les bras de E5

Chaque méthode est exécutée une fois par (condition, graine) jusqu'à son plafond, avec un
point de contrôle tous les 50 pas ; les pertes individuelles sur F, H_cal et la sonde de
l'ensemble conservé sont stockées à chaque point de contrôle, et chaque bras d'arrêt est
rejoué à partir d'elles sans relancer le désapprentissage :

| Bras | Point de contrôle | Coût imputé |
| --- | --- | --- |
| Budget fixe | le budget dev transféré | les passages jusqu'à celui-ci |
| Oracle (borne supérieure, indisponible en pratique) | plus petite distance principale (W1 de log(1 + loss), décision 0010) au modèle réentraîné | les passages jusqu'à celui-ci |
| Retour arrière de type SCRUB+R | après le run complet, celui dont l'erreur sur le forget set est la plus proche de l'erreur sur H_cal, appariée par classe, du modèle final | le run complet |
| MRS (classe, ou classe x difficulté ; statistique AUC ou de queue ; garde-fou d'utilité à 1 point, ou à 2 en analyse de sensibilité) | la décision du contrôleur | les passages jusqu'à la vérification décisive, plus les passages du moniteur |

Un retour arrière aboutit à un point de contrôle antérieur, mais son coût est imputé jusqu'à
la vérification qui l'a déclenché. Le critère de succès pré-enregistré compare la variante
MRS principale (strates classe x difficulté, statistique AUC ; décision 0007) au budget fixe
et à l'oracle sur la distance principale, sous forme de rapport de moyennes sur tous les runs
(condition, graine), avec un calcul ne dépassant, sur aucun run, celui du budget fixe
(protocole, décisions 0009 et 0010). La W1 brute (avec son propre oracle), les trois autres
variantes et un garde-fou d'utilité à 2 points sont déclarés comme analyses de sensibilité
(0012), rapportés séparément et jamais pris en compte dans le verdict.

# 4. Protocole d'évaluation

Comment chaque modèle désappris est jugé. La version qui fait foi est `docs/protocol.md`
(gelée le 29 octobre) ; cette section l'explique pour le lecteur et en donne les raisons.
Les numéros de décision renvoient à `docs/decisions/`.

## Données et règles d'accès

Fashion-MNIST avec des partitions gelées (`splits/v1.json`) :
- D_train : 50 000 exemples, sur lesquels les modèles sont entraînés ;
- H_cal : 5 000 exemples jamais vus que MRS peut utiliser comme références ;
- H_eval : 5 000 exemples jamais vus réservés à l'évaluation (attaques d'appartenance) ;
- l'ensemble de test : 10 000 exemples ;
- un pool P de 20 000 exemples à l'intérieur de D_train, pour E4.

Les constantes de normalisation proviennent de H_cal uniquement. Le code qui entraîne,
désapprend ou arrête un run ne lit jamais H_eval ni l'ensemble de test ; un test l'impose
pour `models/`, `unlearning/`, `calibrate/`, `tune.py` et `stopping.py`. Les réglages,
budgets et seuils sont ajustés uniquement sur une condition de développement distincte (un
forget set aléatoire de 1 % tiré avec sa propre graine), où le modèle réentraîné peut être
utilisé. Toutes les autres conditions les reçoivent gelés.

Les **forget sets** sont aléatoires ou atypiques, à 1 %, 5 % et 10 % de D_train (500,
2 500 et 5 000 exemples). Les ensembles atypiques sont tirés uniformément dans le cinquième
le plus difficile de chaque classe, selon un proxy de difficulté en ajustement croisé. Deux
modèles de demi-taille sont entraînés par graine, et chaque exemple est noté par le modèle
qui ne l'a pas vu. Les ensembles sont équilibrés en classes comme D_train, de sorte que
difficulté et classe ne sont pas confondues. En conséquence, environ 40 % d'un ensemble
atypique de 1 % a une perte faible, car les classes faciles n'ont pas d'exemples vraiment
difficiles (0007).

## L'oracle et le plancher de bruit

La référence pour « comme si le modèle n'avait jamais été entraîné sur F » est un modèle
**réentraîné de zéro** sur D_train privé de F, avec une nouvelle graine. Deux modèles
réentraînés ne sont pas identiques ; chaque nombre de similarité est donc présenté à côté
d'un **plancher de bruit** : la même quantité entre un second réentraînement, de graine
indépendante, et le premier. Une méthode est « aussi proche qu'un réentraînement » sur une
métrique quand sa distance au modèle réentraîné n'est pas mesurablement plus grande que
celle du second réentraînement. Cela est testé par un **bootstrap apparié sur les exemples
du forget set** : les deux distances sont calculées sur les mêmes exemples rééchantillonnés,
et un intervalle de l'excès qui contient 0 signifie qu'il n'y a pas de différence
mesurable. Le runner entraîne un réentraînement de plancher de bruit pour chaque graine, de
sorte que chaque graine a son propre plancher (décision 0015, « Also found »). Le protocole
mentionne encore la seule graine 0.

Un second réentraînement unique est lui-même une référence bruitée. Sur la condition de
développement, cinq réentraînements donnent dix distances réentraînement contre
réentraînement, dont la dispersion est rapportée avec la métrique principale (0010).

## Métrique principale

La métrique principale est la distance de 1-Wasserstein entre les distributions de
log(1 + loss) sur le forget set, modèle désappris contre modèle réentraîné (0010). Elle a
remplacé deux choix antérieurs, chacun après une mesure sur la condition de développement :

| Métrique | Séparation entre l'original et le réentraînement (plus petit signal / plus grand bruit, 5 réentraînements) | Pourquoi pas |
| --- | --- | --- |
| KS (proposition) | 0,92 | inférieure à 1 : l'original se trouve dans la dispersion réentraînement contre réentraînement |
| W1 brut (0006) | 3,3 | porté par une poignée de pertes explosives (10 exemples sur 500 en concentrent 57 %) |
| **W1 de log(1 + loss) (0010)** | **4,6** | retenu : il est sensible à l'ampleur du déplacement des pertes, mais borné pour les pertes explosives |

Le W1 brut et KS sont toujours rapportés, et le W1 brut est une analyse de sensibilité
déclarée (0012). Les deux changements ont précédé toute donnée E5 ou E2 et sont signalés
comme des écarts par rapport à la proposition.

## Mesures secondaires

- **Utilité :** précision et perte sur F, sur l'ensemble conservé et sur l'ensemble de test.
- **Attaques d'appartenance de population :** seuils sur la perte, la confiance top-1 et
  l'entropie, qui opposent F à H_eval. Chacune donne une AUC avec un intervalle bootstrap
  sur les exemples à 95 % et le TPR à 1 % de FPR. La cible est l'**AUC du modèle
  réentraîné**, pas 0,5. Sur les ensembles atypiques, elle est bien en dessous de 0,5, car
  les exemples difficiles ont des pertes plus élevées que les exemples jamais vus typiques.
- **Tests par exemple sur ensembles de modèles (E4) :** 16 originaux entraînés sur P et
  2 × 16 modèles réentraînés sans F, chaque méthode étant appliquée à chaque original. Les
  scores sont KLoM-lite (une KL gaussienne entre les marges des deux ensembles sur un
  exemple) et un test du rapport de vraisemblance (LRT) en leave-one-out.
  - Le LRT est égalisé en taille : écarter un modèle d'un côté en exclut aussi un de
    l'ajustement de l'autre côté. Sans cela, deux moitiés du même ensemble réentraîné
    obtenaient 0,42 au lieu de 0,5 dans le pilote (0011).
  - Chaque comparaison porte sur 8 contre 8 modèles, en ajustement croisé. La référence
    compare deux moitiés de l'ensemble réentraîné, et chaque ensemble est rapporté par
    rapport à elle avec un intervalle apparié sur les exemples. Chaque méthode est aussi
    comparée à l'original et aux autres méthodes sur les mêmes points, et KLoM est donné à
    la fois comme différence de médianes et comme médiane des différences par exemple.
  - Les attaques de population sont menées sur les mêmes modèles E4 en cache, de sorte que
    les deux audits de RQ4 peuvent être comparés modèle par modèle, sur une échelle
    commune : la part de l'écart de l'original au réentraînement qu'une méthode laisse
    subsister.
- **Validité et calibration de l'indicateur (H7a, H7b) :**
  - H7a confronte les originaux et les réentraînements en cache à la bande de la règle
    gelée, lue sur les courbes E5, avec un verdict signé, et mesure la puissance sur des
    sous-ensembles de chaque forget set. La façon dont les bandes d'une condition se
    combinent, et le fait qu'un run divergé n'en ait aucune, ont été fixés après avoir vu
    les données (0019, signée par les deux).
  - H7b corrèle |g| avec la distance au réentraînement sur l'ensemble des vérifications, à
    côté d'une baseline fondée sur le compteur de pas. Elle est descriptive (0017). Son volet
    E4 (|g| contre KLoM-lite par point de contrôle) a été spécifié avant la mesure, et vu
    depuis (0017 ; `e4_ensembles_h7b.md`).
- **Coût :** passages d'exemple (un passage forward seul compte pour 1/3) ; FLOPs pour la
  régression logistique ; temps écoulé (médiane de 3 runs chronométrés, H4) et pic de
  mémoire sur un portable de mesure désigné (0002).

## Runs, graines et échecs

- **Graines et machines.** Chaque condition E1, E2, E3 et E5 a trois graines. E4 a un
  forget set par type et 16 modèles de chaque côté, et la condition dev une graine. Chaque
  graine est présentée individuellement, et aucun test de significativité n'est mené sur
  trois graines.
- **Mesure du temps.** Les temps d'E1, E2 et E3 proviennent du portable de mesure. E4 mesure
  la confidentialité et a tourné dans le cloud.
- **Réplication.** E1 a tourné dans le cloud et sur le portable de mesure. Les verdicts par
  graine diffèrent : NegGrad+ est dans les limites du plancher de bruit sur les trois
  graines du portable, mais dans le cloud son intervalle en W1 brut excluait 0 sur deux
  graines (`mvp.md`). Un troisième run, sur le portable de Hiba, utilisait une version
  antérieure du code : le W1 brut comme métrique principale et SCRUB v1 à 550 pas, avant
  0013. En W1 brut moyen, le fine-tuning est le plus éloigné du réentraînement et NegGrad+
  le plus proche sur les trois machines. SCRUB se situe entre les deux partout, mais l'outil
  de réplication signale sa colonne sur le portable de Hiba au lieu de la comparer.
- **Runs divergés.** Un run dont les poids deviennent non finis est compté comme divergé
  dans chaque colonne, et n'est jamais moyenné ni écarté (0015).
- **Changements après avoir vu les données.** Chacun est listé dans les écarts du
  protocole, avec le moment où il a été fait par rapport aux données.
- **Limites des métriques.** La distance entre paramètres est rapportée pour le CNN comme
  simple diagnostic, jamais comme preuve d'oubli. Aucun résultat ici n'est une garantie
  formelle d'oubli pour un réseau de neurones.

# 5. Résultats

## 5.1 Confidentialité et utilité (RQ1-RQ4, RQ6)


La condition atypique 1 % a été vue avant le gel du protocole ; les affirmations agrégées
qui l'incluent le précisent.

Toutes les lignes proviennent du portable de mesure, sauf E4 (cloud, 0011). Les méthodes
tournent à leurs budgets transférés, réglés sur la condition dev : fine-tuning 450 pas,
NegGrad+ 300, SCRUB (max_epochs 1) 774.

### Statut des questions de recherche

| RQ | Prédiction (protocole) | Verdict |
| --- | --- | --- |
| RQ1 | À 1 % aléatoire, NegGrad+ et SCRUB ramènent l'appartenance de population au niveau du réentraînement ; le fine-tuning non | **non étayée sur les ensembles de modèles d'E4** : aucune méthode n'atteint l'AUC de l'ensemble réentraîné (NegGrad+ +0,021, SCRUB +0,024, fine-tuning +0,028, tous les intervalles excluant 0) ; **non concluante sur des modèles uniques** (E1) : un écart de 0,02 d'AUC, trop faible pour classer les méthodes |
| RQ2 | Sur les données de test, les méthodes sont dans les limites du plancher de bruit ; sur le forget set, elles ne le sont pas | **étayée sur le forget set** (exceptions : NegGrad+ sur 3 graines sur 3 et SCRUB sur 1 graine sur 3 à 1 % aléatoire) ; **non concluante sur les données de test**, sauf SCRUB à 1 % aléatoire (2 graines sur 3) |
| RQ3 | La perte de précision en test croît avec la taille du forget set et est maximale pour les méthodes fondées sur l'ascension | **non étayée pour le fine-tuning et NegGrad+** aux budgets transférés ; le passage d'ascension de SCRUB effondre le modèle à 5 % et 10 % (0015) |
| RQ4 | Les attaques de population rapportent moins de signal résiduel que les tests par exemple sur ensembles de modèles | **non étayée** sur les mêmes modèles E4 : l'attaque de population sépare elle aussi chaque ensemble du réentraînement, sur les deux forget sets, et laisse une part de l'écart de l'original proche de celle du test par exemple pour le fine-tuning et NegGrad+ |
| RQ6 | Les forget sets atypiques laissent plus de signal résiduel que les aléatoires à utilité égale | **étayée** dans l'excès apparié sur chaque graine (4,1-4,7x à 5 % et 10 %) ; plus faible en unités de plancher de bruit, et inversée sur une graine |

### RQ1 : attaques d'appartenance de population

À 1 % aléatoire, l'attaque sur les pertes donne les AUC suivantes, moyennes sur 3 graines,
chacune avec un intervalle bootstrap sur les exemples d'environ ±0,025 :

| Modèle | AUC |
| --- | --- |
| original | 0,529 |
| réentraîné | 0,512 |
| fine-tuning | 0,528 |
| NegGrad+ | 0,521 |
| SCRUB | 0,527 |

Les attaques par confiance et par entropie concordent. Le TPR à 1 % de FPR est au niveau du
hasard pour chaque modèle. Le jalon G1 tel qu'il était formulé (intervalles disjoints) a
échoué dans le cloud et sur le portable de mesure (0005). La différence d'AUC de perte
**appariée** entre l'original et le modèle réentraîné exclut bien 0 sur les trois graines
du portable de mesure, et le G1 reformulé (part de la queue) passe sur les trois (`mvp.md`,
`gate_g1.csv`). L'attaque voit donc bien l'original, mais la différence est d'environ
0,02 d'AUC, trop faible pour dire quelle méthode atteint le niveau du réentraînement ;
NegGrad+ est celle qui déplace le plus l'AUC vers ce niveau. À 5 % et 10 % aléatoires,
chaque AUC est à 0,02 près de celle du modèle réentraîné, y compris pour l'original.

**La même attaque sur les ensembles de modèles d'E4** (`e4_ensembles_population.md`, forget
set aléatoire, 200 points, 16 modèles par ensemble, AUC de l'attaque sur les pertes contre
le même échantillon de H_eval) a la puissance qui manque à un modèle unique. Deux moitiés de
l'ensemble réentraîné diffèrent de -0,005 [-0,012 ; +0,002]. Tous les autres ensembles se
situent mesurablement au-dessus de l'ensemble réentraîné :

| Ensemble | AUC moins celle de l'ensemble réentraîné [95 %, exemples] |
| --- | --- |
| original | +0,029 [+0,019 ; +0,040] |
| fine-tuning | +0,028 [+0,019 ; +0,038] |
| NegGrad+ | +0,021 [+0,013 ; +0,029] |
| SCRUB (max_epochs 1) | +0,024 [+0,015 ; +0,032] |

Aucune méthode, NegGrad+ et SCRUB compris, ne ramène l'appartenance de population au niveau
du réentraînement ; la prédiction de RQ1 n'est donc pas étayée sur ces modèles. Les budgets
d'E4 sont transférés sous forme d'époques sur un pool de 20 000 exemples (0011) ; ce ne
sont donc pas les modèles d'E1.

### RQ2 : données de test contre forget set

**Sur l'ensemble de test**, le résultat est non concluant, sauf pour SCRUB à 1 % aléatoire.
L'accord en test avec le modèle réentraîné n'a pas d'intervalle, et le seul étalon est la
dispersion propre de l'original autour du plancher de bruit (de −0,9 à +0,5 points selon
les cellules). Cet étalon d'« environ un point » a été choisi après avoir vu les données.
- Le fine-tuning et NegGrad+ restent dans cet étalon de 1 % à 10 % aléatoires (de −0,6 à
  +0,1 points). Sur les ensembles atypiques, y compris atypique 1 %, qui a été vu avant le
  gel, ils atteignent −1,2 points (NegGrad+, atypique 10 %).
- SCRUB à 1 % aléatoire est le cas le plus net : −0,85 ; −1,76 et −2,02 points, au-delà de
  la dispersion de l'original sur 2 graines sur 3.
- La divergence JS en test ne distingue pas SCRUB. Sur les six cellules (atypique 1 %
  compris, vu avant le gel), elle est au-dessus de son plancher dans 18 runs sur 18 pour
  NegGrad+, 15 sur 18 pour le fine-tuning, 10 sur 18 pour l'original, et 6 runs non
  divergés sur 6 pour SCRUB (12 divergés, 0015).

**Sur le forget set**, la distance principale sépare chaque méthode du réentraînement à
chaque taille (runs non divergés ; 12 runs SCRUB ont divergé, 0015), avec deux exceptions à
1 % aléatoire (`mvp.md`) : NegGrad+, dont l'intervalle d'excès apparié contient 0 sur les
trois graines, et SCRUB sur la graine 1 (+0,011 [−0,014 ; +0,034]). L'accord des
prédictions est plus grossier. À 1 % aléatoire, même l'excès d'accord de l'original contient
0. À partir de 5 %, et sur chaque ensemble atypique (atypique 1 % a été vu avant le gel), il
exclut 0 pour l'original et pour presque tous les runs des méthodes. Les exceptions sont
NegGrad+ sur une graine atypique 1 %, et une graine aléatoire 5 % à la limite.

![Figure 1. Distance au réentraînement en planchers de bruit : W1 de log(1 + loss) sur le forget set divisé par la distance réentraînement contre réentraînement de la graine, par cellule E2 et par méthode, un point par graine ; l'original non modifié en gris ; 1 = aussi proche qu'un second réentraînement (`e2_grid.md`).](figures/fig_e2_floors.png){width=100%}

### RQ3 : utilité

| Méthode | Précision en test moins celle du modèle réentraîné |
| --- | --- |
| fine-tuning | moyennes entre −0,3 et +0,5 points dans chaque cellule |
| NegGrad+ | moyennes entre −0,5 et +0,2 points dans chaque cellule |
| SCRUB (max_epochs 1) à 1 % | −1,1 (aléatoire) et −0,3 (atypique) points |
| SCRUB (max_epochs 1) à 5 % et 10 % | divergé dans chaque run : précision en test 0,10 (0015) |

Les lignes regroupent cellules aléatoires et atypiques (atypique 1 % a été vu avant le gel).
Pour le fine-tuning et NegGrad+, la perte de précision ne croît pas avec la taille aux
budgets transférés, car les méthodes bougent à peine au-delà de 1 % (`e2_grid.md`, point de
lecture 1) ; la prédiction de RQ3 supposait des budgets qui atteignent le réentraînement.
SCRUB est un effet de taille d'une autre nature : son passage d'ascension (max) est inerte à
1 % et effondre le modèle à 5 % et 10 % (0015), de sorte que sa perte de 1,1 point à 1 %
n'est pas due à l'ascension. La précision sur l'ensemble conservé raconte la même histoire :
SCRUB perd plus de 1 point sur deux des trois graines E1 (1,86 et 2,65), les autres méthodes
moins de 0,7.

### RQ4 : tests par exemple sur ensembles de modèles et attaques de population, sur les mêmes modèles

E4 compare, exemple par exemple, des ensembles de 16 modèles désappris à 16 modèles
réentraînés. Chaque ensemble est rapporté par rapport à la référence réentraînement contre
réentraînement, qui se situe au niveau du hasard (précision du LRT 0,497-0,514). Intervalles
appariés à 95 % sur 200 exemples :

| Ensemble (forget set) | Précision du LRT moins la référence, aléatoire 1 % | Atypique 1 % |
| --- | --- | --- |
| original | +0,074 [+0,047 ; +0,102] | +0,232 [+0,200 ; +0,264] |
| fine-tuning | +0,070 [+0,045 ; +0,097] | +0,207 [+0,176 ; +0,240] |
| NegGrad+ | +0,046 [+0,024 ; +0,071] | +0,133 [+0,108 ; +0,159] |
| SCRUB (max_epochs 1) | +0,085 [+0,059 ; +0,112] | +0,174 [+0,145 ; +0,203] |

![Figure 2. E4, LRT par exemple sur le forget set : précision moins la référence réentraînement contre réentraînement, avec des intervalles bootstrap appariés à 95 % sur les exemples (16 modèles de chaque côté, 8 contre 8 par comparaison ; `e4_intervals.md`).](figures/fig_e4_intervals.png){width=100%}

- **Chaque intervalle exclut 0 : aucune méthode n'atteint le réentraînement, exemple par
  exemple.**
- **Ce que chaque méthode retire, par rapport à l'original sur les mêmes points** (apparié) :
  - NegGrad+ retire une part mesurable : -0,028 [-0,043 ; -0,013] en aléatoire et -0,098
    [-0,122 ; -0,075] en atypique, soit 38 % et 42 % de l'excès de l'original en
    estimations ponctuelles. Elle retire plus que les deux autres méthodes sur les deux
    forget sets (p. ex. NegGrad+ moins SCRUB -0,039 [-0,056 ; -0,021] en aléatoire).
  - Le fine-tuning ne retire rien de mesurable en aléatoire (-0,004 [-0,015 ; +0,007]) et
    une part faible mais réelle en atypique (-0,025 [-0,034 ; -0,014]).
  - SCRUB ne se distingue pas de l'original en aléatoire (+0,011 [-0,009 ; +0,030]) et
    retire -0,058 [-0,073 ; -0,042] en atypique.
  - KLoM-lite est plus sévère : selon KLoM, aucune méthode ne rend les marges sur le forget
    set mesurablement plus proches du réentraînement que celles de l'original.
- **Le test du protocole : l'attaque de population sur les mêmes modèles**
  (`e4_ensembles_population.md`). Elle sépare chaque ensemble du réentraînement sur les deux
  forget sets, face à des planchers de -0,005 [-0,012 ; +0,002] (aléatoire) et -0,001
  [-0,008 ; +0,006] (atypique), p. ex. NegGrad+ +0,021 [+0,013 ; +0,029] et +0,045
  [+0,034 ; +0,058]. Sur une échelle commune, la part de l'écart de l'original que chaque
  méthode laisse subsister (population : avec un intervalle à 95 % ; LRT par exemple : un
  rapport des estimations ponctuelles ci-dessus, sans intervalle) :

  | Forget set | Méthode | Attaque de population | LRT par exemple |
  | --- | --- | --- | --- |
  | aléatoire | fine-tuning | 96 % [90 % ; 103 %] | 95 % |
  | aléatoire | NegGrad+ | 72 % [61 % ; 81 %] | 62 % |
  | aléatoire | SCRUB | 81 % [65 % ; 97 %] | 115 % |
  | atypique | fine-tuning | 92 % [89 % ; 95 %] | 89 % |
  | atypique | NegGrad+ | 59 % [50 % ; 67 %] | 57 % |
  | atypique | SCRUB | 83 % [76 % ; 88 %] | 75 % |

  **La prédiction de RQ4 n'est pas étayée ici.** Sur les mêmes ensembles de 16 modèles,
  l'attaque de population détecte chaque méthode, et les deux audits trouvent que NegGrad+
  est celle qui retire le plus. Pour le fine-tuning et NegGrad+, les deux parts sont
  proches. Seul SCRUB en aléatoire diffère dans le sens prédit : le rapport par exemple
  dépasse 100 % (115 %), l'attaque de population donne 81 %. Ce 115 % est un rapport
  d'estimations ponctuelles : SCRUB moins l'original vaut +0,011 [-0,009 ; +0,030]
  (`e4_intervals.md`), donc SCRUB n'est pas mesurablement au-dessus de l'original. Hayes et al.
  ont constaté que les attaques de population rapportaient moins à plus grande échelle ;
  ici, l'AUC de population est moyennée sur 16 modèles.
- **Sur des modèles uniques, le constat de population est plus faible** (E1, modèles
  différents de ceux d'E4). À 1 % aléatoire, l'original et le modèle réentraîné diffèrent
  d'environ 0,02 d'AUC (RQ1), et la distribution des pertes de NegGrad+ est dans les limites
  du plancher de bruit sur les trois graines du portable de mesure (W1, pas une attaque
  d'appartenance) ; sur la machine cloud, son intervalle en W1 brut excluait 0 sur deux
  graines. Un audit sur modèle unique en dit donc moins que l'un ou l'autre des tests sur
  ensembles de modèles.
- **Les changements sur les autres points se lisent aussi par rapport à l'original.** En
  atypique, l'original lui-même s'écarte du réentraînement sur les points conservés (KLoM
  +0,045 [+0,004 ; +0,081]). Par rapport à l'original, chaque méthode modifie mesurablement
  d'autres points (précision du LRT, points conservés et jamais vus) :
  - fine-tuning : aléatoire conservés +0,021 [+0,008 ; +0,034] ; rien de mesurable sur les
    trois autres (atypique conservés +0,005 [-0,009 ; +0,018]) ;
  - NegGrad+ : les quatre, aléatoire conservés +0,022 [+0,007 ; +0,034] et jamais vus +0,020
    [+0,008 ; +0,032], atypique conservés +0,028 [+0,007 ; +0,048] et jamais vus +0,023
    [+0,005 ; +0,041] ;
  - SCRUB : les quatre, et le plus (aléatoire conservés +0,084, jamais vus +0,069 ;
    atypique +0,047 et +0,042).

  La précision en test diffère de celle du réentraînement d'au plus 0,007 ; seul le test
  par exemple le montre donc.
- `e4_intervals.md` contient 120 intervalles (72 par rapport à la référence, 36 par rapport
  à l'original, 12 entre méthodes), sans correction pour comparaisons multiples ; environ 6
  pourraient donc exclure 0 par hasard. Les intervalles limites ont peu de poids isolément.

Réserve : E4 entraîne sur le pool P (20 000 exemples) avec 200 exemples du forget set, et
les budgets sont transférés sous forme d'époques (0011). Ses deux audits proviennent des
mêmes modèles, comme le demande RQ4 ; les résultats de population sur modèle unique (E1,
E2) proviennent d'autres modèles et ne leur sont pas comparés exemple par exemple.

### RQ6 : les suppressions atypiques laissent plus de signal

À taille égale, l'original est 4 à 5 fois plus loin du réentraînement sur les ensembles
atypiques que sur les aléatoires : 4,2x à 5 % (distance principale 0,394 contre 0,095 ; par
graine 4,1-4,3x) et 4,4x à 10 % (0,420 contre 0,095 ; par graine 4,2-4,6x) dans les cellules
confirmatoires, et 4,9x à 1 %, vu avant le gel (0,409 contre 0,084, avec des planchers de
0,024 et 0,015).
- **Dans l'excès apparié du protocole** (la distance moins celle du second réentraînement,
  sur les mêmes exemples rééchantillonnés), le rapport est de 4,2-4,3x à 5 % et de
  4,1-4,7x à 10 % par graine. Chaque borne inférieure atypique (au moins 0,339) est
  au-dessus de chaque borne supérieure aléatoire (au plus 0,106).
- **En unités de plancher de bruit**, la comparaison est plus bruitée, car le plancher est
  plus grand sur les ensembles atypiques (0,014 et 0,018, contre 0,006 et 0,005 à 5 % et
  10 % aléatoires) et chaque graine a un seul second réentraînement. Le rapport moyen se
  réduit à 1,9x à 5 % (31,8 contre 16,4 planchers) et 1,3x à 10 % (25,4 contre 20,1). Par
  graine, il vaut 2,7 ; 2,1 et 1,0 à 5 %, et 0,9 ; 1,8 et 1,3 à 10 % : sur la graine 0 à
  10 %, il s'inverse (18,0 contre 20,5 planchers).

L'excès d'E4 est trois fois plus grand (+0,232 contre +0,074).
Chaque méthode laisse plus de signal résiduel sur les ensembles atypiques, à la fois en
distance restante (`e2_grid.md`) et dans le test sur ensembles de modèles (tableau
ci-dessus). La précision en test est comparable (à 0,5 point près pour le fine-tuning et
NegGrad+). La prédiction tient à cette échelle, comme Zhao et al. (2024) le rapportent pour
des modèles plus grands.

### Ce que cette section n'affirme pas

Ce sont des résultats empiriques sur Fashion-MNIST avec un petit CNN et trois méthodes à
budgets transférés. Aucun résultat n'est une garantie formelle d'oubli pour un réseau de
neurones, et rien ici ne constitue une affirmation sur la conformité juridique.

## 5.2 Coût (RQ5)


RQ5 (protocole) : *à 1 %, les méthodes approchées ont besoin d'une petite fraction des
évaluations de gradient d'un réentraînement ; l'avantage diminue quand le forget set grandit.
Pour la régression logistique, construire la hessienne coûte à peu près autant qu'un
réentraînement L-BFGS, donc la suppression de Newton n'est rentable qu'avec une hessienne
précalculée sur toutes les données, et son coût croît alors avec la taille du forget set.*

### E1, forget set aléatoire de 1 % : CNN, portable de mesure

Portable de mesure (décision 0002) : Intel Core (famille 6, modèle 142), Windows 11,
4 threads, PyTorch 2.14.1 CPU ; 28,3 s par époque de 50 000 exemples lors de la courte
calibration E0, mais 37-58 s en régime soutenu dans E1 et 19-20 min par réentraînement dans
E2. Trois graines ; les secondes de désapprentissage sont la médiane de trois runs
chronométrés de la même tâche.

| Méthode | Passages / réentraînement | Secondes / réentraînement (graines 0, 1, 2) | Secondes (graines 0, 1, 2) | Mémoire ajoutée par la tâche (Mo) |
| --- | --- | --- | --- | --- |
| Réentraînement (référence) | 100 % | 100 % | 934, 749, 745 | 203, 184, 0 |
| Second réentraînement (même tâche) | 100 % | 110 %, 114 %, 124 % | 1 027, 855, 924 | 48, 70, 37 |
| Fine-tuning (450 pas) | **5,8 %** | 10,0 %, 6,6 %, 7,6 % | 93, 50, 56 | 105, 63, 29 |
| NegGrad+ (300 pas) | **7,8 %** | 8,8 %, 8,6 %, 9,9 % | 83, 65, 73 | 94, 57, 71 |
| SCRUB, max_epochs 1 (774 pas) | **13,4 %** | 14,9 %, 17,4 %, 21,9 % | 139, 130, 163 | 68, 93, 85 |

- **Première moitié de RQ5 à 1 % : étayée.** Chaque méthode approchée nécessite 6-13 % des
  passages d'exemple d'un réentraînement, et 6,6-21,9 % de son temps écoulé sur le portable
  de mesure.
- **Les passages sont le coût principal ; les secondes sont données à côté, jamais seules.**
  Sur ce portable, le temps écoulé vaut 1,1-1,7 fois le rapport de passages. Deux raisons
  possibles, aucune mesurée : la vitesse du portable lui-même varie de plus que ce facteur
  d'un run à l'autre (28,3 à 58 s par époque ci-dessus), donc un rapport de secondes prises à
  des moments différents en hérite ; et les passages ne comptent ni les écritures de points
  de contrôle (tous les 50 pas) ni le surcoût Python par pas, qui pèsent davantage sur un
  court run de désapprentissage que sur un entraînement de 20 époques.
- **Le temps écoulé est bruité ici.** Le second réentraînement est la même tâche que le
  réentraînement et a pris 10-24 % de temps en plus ; les trois runs chronométrés d'une même
  tâche de désapprentissage présentent un écart allant jusqu'à 40 % (SCRUB, graine 0 : 116, 139, 161 s).
  Certaines des premières tâches ont tourné sur batterie (`mvp.md`). Les différences en
  secondes inférieures à environ 25 % ne sont pas interprétées.
- **SCRUB coûte le plus cher** car son budget réajusté est de 774 pas (décision 0013) et
  chaque pas ajoute au lot de l'ensemble conservé un passage du modèle enseignant en
  propagation avant seule (1/3).
- **Mémoire.** Pic de la plage de travail (working set) par tâche (échantillonné toutes les
  10 ms, pic propre à la tâche). Le désapprentissage ajoute 29-105 Mo à ce que le processus
  occupe au début de la tâche ; le réentraînement ajoute jusqu'à environ 200 Mo. Windows
  réduit les plages de travail entre les tâches, donc le niveau de départ varie (le
  réentraînement de la graine 2 a démarré à son propre pic, d'où 0) ; ces nombres indiquent
  qu'aucune méthode n'a besoin de beaucoup de mémoire à cette échelle, rien de plus.

Sur les trois machines qui ont exécuté E1 (`python -m forgetme.reporting.replication`), les
rapports de passages sont identiques par construction ; les secondes ne sont pas comparées,
puisque chaque machine fait tourner d'autres tâches et d'autres nombres de threads.

### E3 : régression logistique, forget set aléatoire de 1 %, 5 % et 10 %

FLOPs, indépendants du matériel (graines 0-2, identiques d'une graine et d'une machine à
l'autre ; `results/summary/e3_sizes.md`). Les FLOPs du réentraînement comptent un pas de
polissage de Newton et non le démarrage à chaud L-BFGS ; ils sont donc une borne inférieure
et chaque part est une borne supérieure.

| Forget set | GFLOP de la requête (prédits dans 0014) | GFLOP du réentraînement | Requête / réentraînement | Requête + hessienne (213 GFLOP) / réentraînement |
| --- | --- | --- | --- | --- |
| 1 % (500) | 4,7 (4,7) | 211 | 2,2 % | 103 % |
| 5 % (2 500) | 13,2 (13,2) | 203 | 6,5 % | 112 % |
| 10 % (5 000) | 23,9 (23,9) | 192 | 12,5 % | 124 % |

- **Seconde moitié de RQ5 : étayée.** Construire la hessienne sur toutes les données coûte
  environ un réentraînement (101 % à 1 %), donc la suppression de Newton n'est rentable que
  si la hessienne est précalculée une fois et réutilisée d'une requête à l'autre ; une
  requête seule représente alors 2,2-12,5 % d'un réentraînement.
- **Son coût croît avec la taille du forget set, comme prédit**, et sa part croît plus vite
  que ses FLOPs, puisqu'un réentraînement sur moins d'exemples coûte moins : les FLOPs
  correspondent exactement aux prédictions, les parts les dépassent de 0,2 et 1,2 point (0014
  annonçait « légèrement plus »). Les FLOPs par requête croissent de x5,1 pour x10
  exemples, car la résolution fixe de 2,55 GFLOP domine une requête à 1 %.
- La proximité diminue quand la requête grandit (distance comblée : 96,4 %, 93,0 %, 88,6 %) :
  une requête plus grande coûte plus et est aussi moins exacte. Secondes : 0,24 à 0,79 s par
  requête sur le portable de mesure (0002), contre 35-69 s par réentraînement.

### E2 : rapports de passages, prédits avant E2 et mesurés

Les budgets transférés sont des nombres de pas fixes, donc les passages d'une méthode
dépendent à peine de
|F|, alors qu'un réentraînement devient moins coûteux à mesure que l'ensemble conservé rétrécit (20 époques sur |D| - |F|).
Les prédictions ont été écrites avant l'exécution de E2, à partir des seuls budgets. Les
rapports mesurés (trois graines, cellules aléatoires comme atypiques) sont identiques sur
chaque run, puisque les passages ne dépendent pas des données :

| Forget set | Passages du réentraînement | Fine-tuning | NegGrad+ | SCRUB (max_epochs 1) |
| --- | --- | --- | --- | --- |
| 1 % (500) | 990 000 | 5,8 % (5,8 %) | 7,8 % (7,8 %) | 13,4 % (13,4 %) |
| 5 % (2 500) | 950 000 | 6,1 % (6,1 %) | 8,1 % (8,1 %) | 14,3 % (14,3 %), **a divergé dans 6 runs sur 6** |
| 10 % (5 000) | 900 000 | 6,4 % (6,4 %) | 8,5 % (8,5 %) | 15,4 % (15,4 %), **a divergé dans 6 runs sur 6** |

Mesuré (prédit). La ligne 1 % regroupe E1 et le forget set atypique de 1 %.

- **SCRUB à 5 % et 10 % a divergé dans les 12 runs** (décision 0015) : son passage max
  pousse les poids vers NaN. Ses passages y représentent du calcul dépensé sur un run qui a
  échoué ; ils sont donc marqués comme divergés, et non comptés comme un avantage de coût.
- **Le temps écoulé sur le portable de mesure** vaut 3,6-15,5 % d'un réentraînement pour le
  fine-tuning et NegGrad+ selon les cellules de E2, soit 0,6-1,9 fois leur rapport de
  passages, une dispersion plus large que dans E1 (1,1-1,7x). La vitesse du portable varie
  d'un run à l'autre (voir plus haut), donc les secondes restent à côté des passages, jamais
  seules.
- **Avec des budgets fixes, l'avantage sur le réentraînement ne diminue que légèrement**
  quand |F| grandit (fine-tuning de 5,8 % à 6,4 %, NegGrad+ de 7,8 % à 8,5 %). Mais avec ces
  budgets, il n'y a presque aucun oubli au-delà de 1 % (`e2_grid.md`).
- **Le coût pour s'approcher du réentraînement croît avec |F|.** Sur les quatre conditions
  non vues au gel (12 runs par méthode, `e5_unseen_conditions.md` ; les crochets donnent
  l'étendue sur les 12 runs, ce ne sont pas des intervalles) :
  - NegGrad+ : le point de contrôle oracle coûte 15,8 % d'un réentraînement
    [12,8 % ; 17,1 %], contre 8,3 % pour le budget fixe. MRS s'arrête à 19,2 %
    [3,7 % ; 22,0 %] (18,9 % avant 0020).
  - Fine-tuning : 9,4 % [5,0 % ; 12,1 %] pour le point de contrôle oracle, contre 6,2 % ;
    MRS 17,1 % [2,2 % ; 20,1 %] (16,0 % avant 0020).
  - Le budget qui s'approche le plus du réentraînement à 5-10 % coûte donc 1,5-1,9 fois le
    budget transféré (fine-tuning 9,4 / 6,2, NegGrad+ 15,8 / 8,3). La formule « l'avantage
    diminue » de RQ5 se manifeste dans ce coût, et non dans celui du budget fixe.
  - Comme le plafond à 2x est contraignant pour NegGrad+ (l'oracle est au plafond dans
    7 runs sur 12), 15,8 % est une borne inférieure du coût pour atteindre son meilleur
    point.
  - **Avec un plafond à 4x, la borne ne fait que monter** (0016 ; exploratoire, décidé après
    avoir vu les résultats de E2, NegGrad+ seulement, portable de mesure ;
    `x0016_exploratory.md`). Le point de contrôle oracle coûte alors 32,8 % d'un
    réentraînement [31,0 % ; 34,1 %], environ quatre fois le budget fixe, et il est encore au
    plafond dans 8 runs sur 12 et une vérification avant lui dans 4, si bien que le coût du
    meilleur point de NegGrad+ reste une borne inférieure censurée. Ce que cela apporte : la
    distance moyenne passe de 0,181 (oracle à 2x) à 0,095, encore à 4,8-19,7 planchers de
    bruit du réentraînement. Sous le plafond à 4x, MRS s'arrête à 30,0 % [3,7 % ; 43,9 %].
- Les cellules atypiques ont le même |F| que les cellules aléatoires, donc les mêmes
  rapports de passages ; toute différence de rapport coût-efficacité entre forget sets
  aléatoires et atypiques se voit dans la proximité au réentraînement, pas dans les
  passages.

### SSD (méthode facultative, décision 0018) : une méthode en une seule étape

SSD prend une seule décision, sans entraînement et sans point d'arrêt : deux passages
d'importance, l'un sur D = R + F et l'autre sur F (section 3), si bien qu'une requête
coûte |D| + |F| passages d'exemples. Portable de mesure, trois graines par cellule, cellules
aléatoires et atypiques confondues ; les secondes sont la médiane de trois exécutions
chronométrées, rapportées au réentraînement de la même graine (lignes `e2ssd_*`) :

| Forget set | Passages / réentraînement, mesurés (prédits dans 0018) | Avec les importances sur toutes les données précalculées (calculé) |
| --- | --- | --- |
| 1 % (500) | 5,1 % (5,10 %) | 0,05 % |
| 5 % (2 500) | 5,5 % (5,53 %) | 0,26 % |
| 10 % (5 000) | 6,1 % (6,11 %) | 0,56 % |

- **Secondes :** 40-85 s par requête (médiane 50 s), 3,5-11,5 % du réentraînement de la même
  graine ; la tâche a ajouté 0,3-186 Mo de mémoire. Comme dans E1, les secondes restent à
  côté des passages, jamais seules.
- **Le passage sur toutes les données ne dépend pas de la requête**, si bien qu'un
  déploiement pourrait le calculer une fois par modèle original, comme la hessienne de la
  suppression de Newton. La colonne précalculée est calculée à partir des nombres de
  passages, non mesurée.
- **Le coût est comparable à celui du fine-tuning (5,8-6,4 %) et apporte peu.** À 1 %
  aléatoire, SSD finit à 3,2 planchers de bruit du réentraînement [1,3 ; 4,5], entre
  NegGrad+ (1,6) et le fine-tuning (5,4), mais perd plus de 1 point de précision sur
  l'ensemble conservé dans 3 runs sur 3 (15 runs sur 18 au total). Sur les forget sets
  atypiques, elle s'effondre dans 9 runs sur 9 et finit plus loin du réentraînement que le
  modèle non modifié (40,9-71,6 planchers contre 19,8-31,8 ; `e2_grid.md`). Une requête bon
  marché n'est pas un avantage de coût quand le résultat échoue à la limite d'utilité.

## 5.3 Validation de MRS (H7a-H7d) et critère pré-enregistré


**Ce qui a été vu avant le gel.** Les runs E5 sur les forget sets aléatoire et atypique à
1 % (`e5_random`, `e5_atypical`) ont été exécutés et lus avant le gel du protocole, et deux
règles dont dépend le verdict ont été fixées après les avoir vus : la statistique principale
de l'indicateur (0007, après E5 à 1 %) et le garde-fou de dérive avec la règle de moyennage
(0009, après le premier run de E5). Les quatre conditions E2 à 5 % et 10 % n'ont pas été
vues, et ce sont elles qui décident du verdict (protocole, « Critère de succès
pré-enregistré »). La cellule E2 atypique à 1 % (`e2_atypical_01`) est un run distinct, sur
le portable de mesure, après le gel, d'une condition vue avant celui-ci.

### Statut des hypothèses

| Hypothèse | Verdict | Éléments à l'appui |
| --- | --- | --- |
| H7a, calibration | **atteinte en estimation ponctuelle, pas en intervalle de confiance**, pour la variante principale : 34 réentraînements sur 36 acceptés (94 % ; IC à 95 % 81-99 %), 18 modèles originaux sur 18 rejetés, selon une règle de bande fixée après avoir vu les données (0019 ; 28 sur 36 sinon). **Non atteinte** pour l'appariement par classe seule sur les forget sets atypiques | `h7a_calibration.md` |
| H7b, validité | **descriptive** (0017) : le \|g\| principal est positif dans 49 trajectoires sur 51, mais un compteur de pas l'est dans 45 ; \|g\| apporte une information d'ordonnancement surtout là où NegGrad+ fait du sur-oubli. Volet E4 : mitigé, positif sur le forget set atypique et négatif sur l'aléatoire, le plus souvent comme l'horloge | `h7b_validity.md`, `e4_ensembles_h7b.md` |
| RQ7, plus proche qu'un budget transféré (distance seule, sans clause de calcul) | **mitigé** : au-delà de 1 %, MRS finit plus près de l'oracle que le budget fixe pour les deux méthodes, et pour NegGrad+ surtout sur les forget sets atypiques (91,6 % de l'écart contre 67,5 % sur les forget sets aléatoires). À 1 %, MRS finit plus loin pour NegGrad+ (-295 %) et SCRUB (-179 %). Pour le fine-tuning, l'écart est le plus souvent sous le plancher de bruit, et au-delà de 1 % il n'est pas plus grand sur les forget sets atypiques (41,1 % contre 52,8 % ; à 1 % il l'est, 60,1 % contre 54,5 %) | `e5_unseen_conditions.md`, `e5_both_1pct.md`, base de résultats |
| H7c, utilité (critère 7.5) | **non étayée** : NON ATTEINT sur toutes les conditions et sur les conditions non vues ; MRS utilise aussi plus de calcul que le retour arrière | `e5_unseen_conditions.md`, `e5_all_conditions.md` |
| H7d, pourquoi la difficulté compte | **étayée par les décisions de E5** (confirmatoire) ; les angles H7a et H7b concordent | `e5_unseen_conditions.md`, `h7a_calibration.md`, `h7b_validity.md` |

### H7a : l'indicateur accepte-t-il les modèles réentraînés et rejette-t-il le modèle original ?

Six conditions (E1 et les cinq cellules E2) x trois graines donnent 36 tirages réentraînés
(l'oracle et le réentraînement servant au plancher de bruit, pour chaque graine) et 18 modèles
originaux, tous en cache sur le portable de mesure ; rien n'est entraîné. Chaque modèle est
évalué comme E5 évalue un point de contrôle, et la bande est celle de la règle gelée, lue sur
les courbes E5 de la condition (0008). Le verdict est signé, comme MRS le lit : g au-dessus
de la bande signifie « ressemble encore à des données d'entraînement » (rejeté), g en
dessous de moins la bande signifie sur-oubli (MRS ferait un retour arrière, et non un rejet).

| Variante | Tirages réentraînés acceptés | Originaux rejetés (g > epsilon) | Originaux lus comme sur-oubli |
| --- | --- | --- | --- |
| classe x difficulté, AUC (principale) | **34 sur 36** (94 % ; IC à 95 % 81-99 %) | **18 sur 18** | 0 |
| classe x difficulté, queue | 35 sur 36 | 17 sur 18 | 0 |
| classe seule, AUC | 18 sur 36 : **0 sur 18 pour les forget sets atypiques** | 8 sur 18 | **9 sur 18 : tous les originaux atypiques** |
| classe seule, queue | 17 sur 36 : 0 sur 18 pour les forget sets atypiques | 9 sur 18 | 9 sur 18 |

- **La variante principale atteint les 90 % de H7a en estimation ponctuelle, pas en
  intervalle de confiance.** L'intervalle à 95 % contient des valeurs inférieures à 90 %, et
  les deux tirages d'une graine partagent son forget set. Les deux tirages non acceptés se
  situent juste hors de la bande, un de chaque côté (-1,04 et +1,10 largeurs de bande).
- **L'appariement par classe seule échoue dans une direction précise sur les forget sets
  atypiques.** Les modèles réentraînés se situent à environ -25 largeurs de bande, et le
  modèle original non modifié est lu comme ayant déjà oublié. Des références jamais vues,
  appariées par classe seule, sont bien plus faciles que les exemples atypiques du forget set.
- **La puissance baisse avec la taille de la requête, sur les forget sets aléatoires.** Taux
  de rejet des originaux par la variante principale sur des sous-ensembles aléatoires :
  17-30 % à 50 exemples, 37-57 % à 100, 73-93 % à 250, et 100 % à taille complète (500 à
  5 000). Sur les forget sets atypiques, il est de 97-100 % à chaque taille, et les tirages
  réentraînés restent acceptés à 90-98 %. Les petites requêtes de suppression aléatoires sont
  rarement distinguées d'un réentraînement par cet indicateur : c'est une limite de puissance
  statistique, qui concorde avec l'étude dev (0007). Yang & Yeung (2026) donnent une limite
  apparentée mais différente, combinatoire, pour les tests de rang exacts. La bande des
  sous-ensembles utilise le tau propre au modèle évalué (approximation).
- **Une règle fixée après avoir vu les données (0019, signée par les deux).** Le protocole et 0008 ne
  disent pas comment se combinent les bandes des runs de méthode d'une condition, ni quelle
  est la bande d'un run divergé. 0019 fixe les deux : acceptation uniquement à l'intérieur de
  la bande de chaque run, et les 12 runs SCRUB divergés (tau issu de poids NaN) n'ont pas de
  bande. La seconde règle a été décidée après le premier tableau de la réexécution, qui
  incluait ces bandes et donnait à la variante principale **28 sur 36** (78 %, non atteint).
  Les deux chiffres sont rapportés.


![Figure 3. H7a selon la taille du forget set : originaux rejetés et tirages réentraînés acceptés sur des sous-ensembles de 50-250 exemples (chacun contre sa propre bande) et sur les forget sets complets, sous les deux versions de la décision 0019, avec des intervalles de Clopper-Pearson à 95 % (`h7a_calibration.md`).](figures/fig_h7a_power.png){width=100%}

### H7b : |g| suit la distance au réentraînement, et l'horloge aussi

Il s'agit de la corrélation de Spearman, sur les vérifications de chaque trajectoire
stockée, entre \|g_t\| et la distance principale (W1 de log(1 + loss) au modèle
réentraîné). La lecture « positive » a été fixée une fois les courbes disponibles, donc le
résultat est **descriptif** (0017). À côté figure le même coefficient pour un compteur de
pas (-step, « les points de contrôle plus tardifs sont plus proches »).

| Série | Positif (51 trajectoires avec un coefficient) | Médiane | Conditions non vues (24) |
| --- | --- | --- | --- |
| classe x difficulté, AUC (principale) | **49 sur 51** | +0,79 | 24 sur 24, médiane +0,82 |
| classe x difficulté, queue | 48 sur 51 | +0,66 | 22 sur 24 |
| classe seule, AUC | 25 sur 51 | -0,01 | 12 sur 24 |
| classe seule, queue | 26 sur 51 | +0,01 | 12 sur 24 |
| horloge (-step) | 45 sur 51 | +0,83 | 24 sur 24, médiane +0,91 |

- La plupart des trajectoires se rapprochent régulièrement du réentraînement, si bien que le
  temps seul les ordonne. Le |g| principal bat l'horloge dans 21 trajectoires sur 51 (5 sur
  24 non vues).
- Là où le temps ordonne mal la distance (horloge inférieure à 0,5, un seuil choisi après
  avoir vu les courbes ; 11 trajectoires, surtout NegGrad+ à 1 %, qui fait du sur-oubli),
  |g| la bat dans 8 cas sur 11. C'est là que l'indicateur apporte une information
  d'ordonnancement. Une horloge ne peut toutefois pas arrêter un run : elle n'a pas de
  niveau, et c'est ce que teste H7a.
- Les exceptions sont e5_atypical NegGrad+ graine 2 (-0,07) et e5_random fine-tuning
  graine 1 (-0,11).
- **Sur les 12 runs SCRUB divergés (0015), |g| vaut environ 1e-16 avec l'AUC (exactement la
  bande avec la queue), à l'intérieur de la bande, sur des modèles à précision de hasard.**
  L'indicateur lit « apparié » ; seul le garde-fou d'utilité arrête MRS (96 bras sur 96). Une
  vérification de perte non finie a sa place avant l'indicateur : c'est une limite de la
  règle gelée, rapportée, non modifiée.
- **Le volet E4** (|g| contre KLoM-lite par point de contrôle, `e4_ensembles_h7b.md`) a été
  spécifié dans 0017 avant qu'aucun point de contrôle E4 ne soit évalué, et vu depuis
  (signalé dans 0017). Sur les points de contrôle des ensembles de modèles de chaque méthode
  (4-8 points), |g| et KLoM sont positivement corrélés en rang sur le forget set atypique
  (fine-tuning +0,90, NegGrad+ +1,00, SCRUB +0,12) et négativement sur l'aléatoire (-0,90,
  -0,20, -0,36). L'horloge donne les mêmes coefficients, sauf pour le fine-tuning en
  aléatoire (-0,80). En regroupant les deux forget sets, le coefficient est de +0,75 contre
  -0,15 pour l'horloge, mais cela reflète surtout l'écart entre les deux forget sets.
  Descriptif, comme le spécifie 0017 ; avec si peu de points par méthode, cela apporte peu
  dans un sens comme dans l'autre.

### H7c et le critère pré-enregistré : NON ATTEINT

Le critère exige que MRS (variante principale, métrique principale) comble au moins la
moitié de l'écart entre le budget fixe transféré et le point de contrôle choisi par l'oracle.
MRS doit y parvenir pour au moins deux des trois méthodes, en moyenne sur les conditions,
sans plus de calcul que le budget fixe sur chaque run. Le critère n'est atteint ni à 1 %
(vu), ni sur l'ensemble des six conditions, ni sur les quatre conditions non vues.

Runs utilisés par chaque verdict :
- la colonne 1 % ci-dessous correspond à E5 sur les forget sets aléatoire et atypique à 1 %
  (`e5_both_1pct.md` : `e5_random`, `e5_atypical`, cloud, vus avant le gel) ;
- le verdict « ensemble des six conditions » (`e5_all_conditions.md`) utilise `e5_random` et les cinq
  cellules E2, dont `e2_atypical_01`, le run atypique à 1 % propre au portable, dont les bras
  diffèrent de ceux de `e5_atypical` d'au plus 0,109 en distance principale. Là, le
  fine-tuning comble 49,7 % (41,2 %), sous la barre des 50 %, et NegGrad+ 46,5 % (44,4 %),
  tous deux avec plus de calcul que le budget fixe ;
- le verdict sur les conditions non vues utilise les quatre cellules E2 à 5 % et 10 %
  (`e5_unseen_conditions.md`).

Décomposition par méthode, sans modifier le critère. « Comble » désigne un rapport de
moyennes sur les runs ; les valeurs par run suivent le tableau.

| Méthode | 1 % (vu, 6 runs) | 5 % et 10 % (non vus, 12 runs) | Ce qui décide |
| --- | --- | --- | --- |
| Fine-tuning | comble 59 %, plus de calcul | comble 44,9 % (42,1 %), plus de calcul (17,1 % (16,0 %) contre 6,2 % d'un réentraînement) | Peu à combler : l'écart entre budget fixe et oracle est sous le plancher de bruit propre à la graine dans 7 runs non vus sur 12 |
| NegGrad+ | -295 % (-370 %), plus de calcul | **comble 89,1 % (86,7 %)**, plus de calcul (19,2 % (18,9 %) contre 8,3 % d'un réentraînement) | 1 % : le garde-fou d'utilité arrête MRS avant que NegGrad+ n'atteigne l'oracle (4 runs sur 6). 5-10 % : le budget transféré est trop court (oracle au plafond à 2x dans 7 runs sur 12), donc faire mieux que lui coûte du calcul |
| SCRUB (max_epochs 1) | -179 %, dans le budget de calcul | divergé dans 12 runs sur 12 | Son passage max diverge au-delà de 1 % (0015) |

- **Par type de forget set (RQ7, distance seule) :** le MRS de NegGrad+ comble 91,6 % de
  l'écart entre budget fixe et oracle sur les forget sets atypiques à 5 % et 10 % et 67,5 %
  sur les aléatoires ; le fine-tuning 41,1 % et 52,8 %. RQ7 prédisait le gain le plus grand
  sur les forget sets atypiques : cela se vérifie pour NegGrad+ au-delà de 1 %, pas pour le
  fine-tuning au-delà de 1 %. À 1 %, la situation s'inverse : le MRS de NegGrad+ finit plus
  loin que le budget fixe sur les deux types (-49 % aléatoire, -580 % atypique), tandis que
  celui du fine-tuning finit plus près, et davantage sur les forget sets atypiques (54,5 %
  aléatoire, 60,1 % atypique ; `e5_random.md`, `e5_atypical.md`).
- **Par run, sur les conditions non vues :** NegGrad+ comble 80 % (78 %) en moyenne
  (médiane 100 % (99 %), étendue de -47 % à 100 %) ; le fine-tuning -8 % (-11 %) en moyenne
  (médiane 38 %, étendue de -613 % à 100 % (91 %)). Une part fortement négative provient
  d'un écart entre budget fixe et oracle plus petit que le plancher de bruit.
- **Face aux planchers de bruit** (`e2_grid.md` : 0,005-0,006 en aléatoire et 0,014-0,018
  en atypique à 5 % et 10 %) : le MRS de NegGrad+ finit en moyenne 0,0037 (0,0045)
  au-dessus de son oracle, à l'intérieur du plancher de sa graine dans 10 runs sur 12
  (2,5 planchers en atypique 5 % graine 1, 1,07 en aléatoire 5 % graine 2), mais l'oracle
  lui-même est à 12-18 planchers du réentraînement (0,072-0,315). MRS s'approche du meilleur
  point de contrôle qu'offre le run plafonné, et ce point de contrôle reste loin du
  réentraînement.
- **Face au retour arrière** (seconde moitié de H7c, « égale le retour arrière avec moins de
  calcul » ; ne fait pas partie du critère 7.5) : sur les conditions non vues, MRS utilise
  plus de calcul que le retour arrière de type SCRUB+R dans 11 (10) runs sur 12, pour les
  deux méthodes. NegGrad+ : MRS 0,185 (0,186) à 19,2 % (18,9 %) contre 0,211 pour le retour
  arrière à 18,4 %, plus proche de 0,026 (0,025), au-delà du plancher de bruit de la graine
  sur chacun des six runs atypiques et à l'intérieur sur cinq des six runs aléatoires.
  Fine-tuning : MRS 0,225 (0,226) à 17,1 % (16,0 %) contre 0,221 pour le retour arrière à
  15,1 % : la même distance à l'intérieur du plancher de bruit (10 runs sur 12), avec plus
  de calcul. Cette moitié de H7c n'est pas atteinte non plus.

À 5 % et 10 %, l'indicateur continue de signaler le forget set comme ressemblant à des
membres alors que le modèle est encore loin du réentraînement. MRS va jusqu'au plafond dans
8 runs NegGrad+ sur 12, et le garde-fou d'utilité arrête les 4 autres, dont un au pas du
plafond (atypique 5 % graine 2), si bien que MRS atteint le pas 600 dans 9 runs. Ce qui
échoue, c'est la clause de calcul : un budget réglé à 1 % est beaucoup trop court pour
5 000 exemples du forget set, et toute règle qui fait mieux que lui doit dépenser davantage.
Le plafond étant contraignant, ces runs ne peuvent pas montrer où MRS s'arrêterait de
lui-même.

Le run exploratoire de la décision 0016 (plafond à 4x, NegGrad+, post hoc, hors verdict)
mesure cela (`x0016_exploratory.md`). Avec un plafond à 4x, l'oracle est au plafond ou à au plus une vérification de
celui-ci dans 12 runs sur 12, et le |g| de la variante principale n'entre jamais dans la
bande (g/epsilon minimal +1,8). MRS va jusqu'au plafond dans 5 runs aléatoires sur 6 et est
arrêté par le garde-fou d'utilité (4) ou de dérive (2) à 550-900 pas sur les forget sets
atypiques, selon 0020.

![Figure 4. Décision 0016 (exploratoire, post hoc) : NegGrad+ exécuté jusqu'à quatre fois son budget ; distance au réentraînement, en planchers de bruit de chaque graine, à chaque vérification, et point de contrôle que MRS renvoie après la décision 0020, évidé quand un garde-fou l'a arrêté (`x0016_exploratory.md`).](figures/fig_x0016.png){width=100%}

La **décision 0020** (signée par les deux) ramène le garde-fou d'utilité à la règle écrite
(il se déclenche sur une baisse de plus de 1 point ; l'arrondi flottant le faisait se
déclencher à exactement 1). Elle a été identifiée une fois tous les résultats E2 et E5 vus,
et elle redécide 17 bras MRS sur 504 à partir de leurs courbes stockées : 9 à 1 % (relancés
dans le cloud) et 8 dans E2 (relancés sur le portable de mesure). Chacun décide plus tard et
à un coût plus élevé ; `arms_replay.md` n'en liste désormais aucun. Les chiffres ci-dessus
sont post-0020, avec la valeur pré-0020 entre parenthèses. Aucun verdict ne change.

### H7d : l'appariement par difficulté compte sur les forget sets atypiques, et seulement là

**Étayée par les décisions de E5** (confirmatoire) ; les angles H7a et H7b concordent. Les
trois proviennent des mêmes modèles, ils ne constituent donc pas des preuves indépendantes,
mais ils mesurent des choses différentes :

1. **Décisions (E5, conditions non vues).** Sur les forget sets aléatoires, l'appariement
   par classe seule et l'appariement par classe x difficulté décident à la même vérification
   dans chacun des 12 runs et renvoient le même point de contrôle dans 11 (12 avant 0020 ; le
   fine-tuning en aléatoire 5 % graine 1 revient au pas 600 avec la classe seule et au pas
   750 avec classe x difficulté). Sur les forget sets atypiques, l'appariement par classe
   seule s'arrête à la première vérification pour sur-oubli dans **12 runs sur 12** et
   comble -65 % (NegGrad+) et -187 % (fine-tuning). L'appariement par classe x difficulté
   continue et comble 91,6 % (88,9 %) pour NegGrad+.
2. **Calibration (H7a, atypique 1 %, 5 % et 10 % ; 1 % a été vu avant le gel).**
   L'appariement par classe seule n'accepte aucun des 18 réentraînements atypiques (environ
   -25 largeurs de bande) et lit chacun des 9 originaux atypiques comme du sur-oubli,
   c'est-à-dire comme ayant déjà oublié.
3. **Validité (H7b, atypique 5 % et 10 %).** Le |g| par classe seule est anticorrélé à la
   distance au réentraînement pour le fine-tuning et NegGrad+ sur chaque graine (médianes de
   -0,52 à -0,96) : il augmente à mesure que le modèle se rapproche du réentraînement.

Le mécanisme est celui que la proposition avait décrit avant toute donnée. Des exemples
typiques jamais vus de la même classe ont des pertes plus faibles que celles qu'un modèle
réentraîné donne aux exemples atypiques. L'écart par classe seule mesure donc la
difficulté, pas l'appartenance, et l'appariement par difficulté supprime ce facteur de
confusion.

### Ce que cela étaye, et ce que cela n'étaye pas

- **Étayé :** l'appariement par difficulté était ici nécessaire pour les suppressions
  atypiques, pour le fine-tuning et NegGrad+. Sans lui, MRS arrête chaque run atypique à sa
  première vérification.
- **Atteint en estimation ponctuelle seulement (H7a) :** l'indicateur avec appariement par difficulté
  place la totalité des 18 originaux du côté « membre » et 34 tirages réentraînés sur 36 à
  l'intérieur de sa bande (H7a atteinte en estimation ponctuelle, pas en intervalle de
  confiance, selon 0019 ; 28 sur 36 sinon).
- **Descriptif (H7b) :** son |g| diminue à mesure que les points de contrôle se rapprochent
  du réentraînement dans 49 trajectoires sur 51, mais l'essentiel de cet ordonnancement est
  aussi donné par le nombre de pas. Il apporte de l'information surtout là où une méthode
  fait du sur-oubli, et il lit un modèle divergé comme apparié ; seul le garde-fou d'utilité
  le détecte.
- **Non étayé :** MRS comme règle d'arrêt qui bat un budget fixe transféré sans plus de
  calcul, ou le retour arrière avec moins de calcul. À 1 %, le garde-fou d'utilité met fin à
  la plupart des runs NegGrad+ et SCRUB (10 sur 12) ; au-delà de 1 %, c'est le transfert de
  budget qui y met fin.
- **Non revendiqué :** quoi que ce soit au-delà de Fashion-MNIST, de ce CNN et de ces trois
  méthodes (SCRUB tel que réglé, 0013). Aucun résultat n'est une garantie formelle d'oubli
  pour un réseau de neurones.

Réserves : trois graines par condition, un seul portable de mesure pour E2, et E5 à 1 % vu
avant le gel. Règles fixées après avoir vu des données, chacune signalée dans sa décision :
- avant le gel : 0007, 0009 et 0013 (SCRUB corrigé et réglé à nouveau après le calcul de E1
  et de E5 à 1 % ; la colonne SCRUB à 1 % en dépend) ;
- après le gel : 0015 (après une ligne de E2), 0017 et 0019 (après les mesures H7), et 0020
  (une correction ramenant le garde-fou à la règle écrite, après tous les résultats E2 et
  E5 ; les deux versions sont rapportées) ;
- 0016 est post hoc et exploratoire, hors de tout verdict.

# 6. Limites

**Échelle.** Un seul jeu de données (Fashion-MNIST), un petit CNN (421 642 paramètres) et une
régression logistique L2, entraînés sur des CPU d'ordinateurs portables. Rien ici n'est
extrapolé à de grands modèles ou à d'autres données. Les coûts sont donnés en passages
d'exemple et en secondes sur un portable précisé ; une accélération à cette échelle dit peu
de chose des grands modèles, pour lesquels un réentraînement coûte des semaines plutôt que
des minutes.

**Un jeu de données où l'oubli est difficile à voir.** Fashion-MNIST est presque dégénéré
pour l'évaluation du désapprentissage : Mavrothalassitis et al. (2025, annexe) trouvent les
modèles original et réentraîné « trop similaires sur les points du forget set, ce qui peut
gonfler le succès apparent », Fashion-MNIST n'étant que modestement meilleur que MNIST.
Notre propre jalon G1 dit la même chose : à 1 % aléatoire, l'AUC des pertes du modèle
original sur le forget set est de 0,517-0,545, contre 0,501-0,530 pour le modèle
réentraîné, et G1 a échoué tel qu'il était écrit. Chaque mesure de similarité est donc
présentée face au plancher de bruit réentraînement contre réentraînement. Le signal est plus
fort sur les forget sets atypiques : dans le pilote de E4 (3 contre 3 modèles), le test par
exemple sur le modèle original atteint une précision de 0,66 sur un forget set atypique,
contre 0,55 sur un forget set aléatoire.

**Empirique, non formel.** Aucun résultat n'est une garantie d'oubli pour le CNN. La
proximité au réentraînement est mesurée sur des statistiques choisies (W1 des pertes du
forget set, accord, divergence JS, tests d'appartenance de population et par exemple) face à
un plancher de bruit réentraînement contre réentraînement ; un modèle peut égaler le
réentraînement sur ces statistiques et différer ailleurs. Le seul énoncé formel concerne le
volet convexe, sous les hypothèses de Guo et al., et notre suppression de Newton omet leur
perturbation de la perte : elle n'est donc pas certifiée non plus. Aucune conformité légale
n'est revendiquée, ni explicitement ni implicitement.

**Le réentraînement est une distribution.** Chaque « aussi proche qu'un réentraînement » se
compare à un ou deux tirages réentraînés par condition (16 par côté dans E4) ; la référence
elle-même est donc bruitée.

**La distance entre paramètres n'est pas une preuve.** Pour le CNN, des données différentes
peuvent donner les mêmes poids (Thudi et al. 2022), le bruit dû à la graine est grand et les
neurones peuvent être permutés ; la distance mesurée entre deux réentraînements (1,40) égale
celle du modèle original (1,41). Elle n'est rapportée qu'à titre de diagnostic.

**Décisions prises après avoir vu des données.** Ces règles ont changé après une première
mesure et sont déclarées avec leurs décisions :
- le critère de Newton (0004) ;
- la statistique du jalon G1 (0005) ;
- la métrique principale KS -> W1 (0006, avant toute donnée de E2/E5) ;
- la statistique principale de l'indicateur (0007, après E5 à 1 %) ;
- le garde-fou de dérive et la règle de moyenne du critère de succès (0009, après le premier
  run de E5) ;
- le passage max de SCRUB (0013, après E1 et E5 à 1 %) ;
- la règle de rapport des runs divergés (0015, après une ligne de E2) ;
- la lecture descriptive de H7b (0017, après les courbes) ;
- la façon dont les bandes de H7a se combinent, et le fait que les runs divergés n'en ont pas
  (0019, signée par les deux, après la ré-exécution sur le portable) ;
- le garde-fou d'utilité corrigé pour suivre la règle écrite, « plus de 1 point » (0020,
  après tous les résultats de E2 et E5 ; les deux versions sont rapportées).

Deux autres décisions ont été rédigées après les résultats principaux : le run exploratoire
de NegGrad+ avec un plafond à 4x (0016, post hoc, hors de tout verdict) et SSD comme méthode
d'extension (0018, au titre de la clause de la proposition prévue pour un G3 atteint tôt).

Le protocole a été gelé après que E1, E3 et E5 à 1 % avaient été vus ; seuls E2 à 5 %/10 %
et E4 sont confirmatoires (docs/protocol.md).

**La base empirique de la règle d'arrêt.** MRS est calibré sur une seule condition dev (1 %
aléatoire, une graine) et évalué sur des forget sets de 500 à 5 000 exemples. À 500
exemples, le signal de l'indicateur ne vaut que 1,5-2,5x sa tolérance : une limite de
puissance statistique propre aux petites demandes de suppression. Yang & Yeung (2026,
Proposition 1) donnent une limite voisine mais différente, combinatoire, pour les tests de
rang exacts avec correction de Holm (la plus petite p-valeur atteignable est 1/C(m+n, m)) ;
selon leurs termes, « la contrainte est combinatoire plutôt que statistique », et à
m = n = 40 elle est « satisfaite avec une large marge » : ce n'est donc pas la limite que
nous mesurons. Le proxy de difficulté utilisé pour l'appariement est lui-même entraîné sur
des données qui incluent le forget set ; une règle déployée exigerait de le mettre à jour ou
de justifier qu'il est sans danger.

**Choix fixés.** Les hyperparamètres ont été réglés une seule fois, sur la condition dev,
puis transférés ; d'autres grilles, budgets ou optimiseurs pourraient changer les chiffres
de chaque méthode. La configuration propre aux auteurs de SCRUB n'a pas fait bouger le
modèle sur notre condition dev (W1 au réentraînement de 0,235, comme le modèle original) ;
SCRUB a donc tourné avec un taux réglé sur la condition dev, qui se situe à la limite
d'utilité. **Le SCRUB que nous évaluons n'est pas le mécanisme max-min de SCRUB** : avec
l'unique époque max réglée, le seul passage max a lieu alors que l'élève est encore égal à
l'enseignant, là où le gradient de la KL est nul. À 1 % (quatre batchs max), aucun pas max
effectif n'est fait et notre SCRUB agit comme un fine-tuning régularisé par distillation. À
5 % et 10 %, le même passage amplifie environ six fois par batch une KL de l'ordre de la
précision flottante, et le modèle diverge vers des poids NaN (décision 0015) : les cellules
de SCRUB à 5 % et 10 % enregistrent que le réglage retenu ne se transfère pas, et sont
rapportées comme divergées. Les réglages où les pas max agissent effectivement perdaient
plus de 1 point de précision sur l'ensemble conservé sur la condition dev (décision 0013).
Les conclusions sur SCRUB portent donc sur SCRUB tel que réglé à cette échelle sous une
limite d'utilité de 1 point, et non sur son pas de maximisation. Son budget réglé (774 pas)
est quasiment à égalité avec 550 pas sur une courbe bruitée, et son passage max a été fixé
après une première exécution de E1 et E5 à 1 % (0013, déclaré).

## Limites de l'évaluation

**Peu de tirages, en tout.** Trois graines par condition : les graines sont donc présentées
individuellement et jamais soumises à un test de significativité. Chaque graine a deux
tirages réentraînés (l'oracle et le réentraînement du plancher de bruit), qui partagent son
forget set. E4 a 16 modèles par côté, un forget set par type et 200 points par forget set.
Ses intervalles couvrent l'échantillonnage des exemples ; l'échantillonnage des modèles est
moyenné par cross-fitting mais n'a pas d'intervalle propre.

**Beaucoup d'intervalles, aucune correction.** `e4_intervals.md` rapporte environ 120
intervalles (72 par rapport à la référence, 36 par rapport au modèle original, 12 entre
méthodes) sans correction pour comparaisons multiples ; en l'absence d'effet réel, environ 6
excluraient donc 0 par hasard. Les cas limites sont signalés là où ils apparaissent.

**Deux statistiques par exemple qui sont parfois en désaccord.** KLoM-lite signale des cas
que le LRT ne signale pas (NegGrad+ sur les points atypiques jamais vus), et sa différence
de médianes peut exclure 0 là où la médiane des différences par exemple ne l'exclut pas. Les
deux sont rapportées. La précision du LRT est aussi trompée par un modèle cassé ; elle est
donc toujours lue à côté de l'utilité.

**Les attaques de population sur un seul modèle sont faibles ici.** À 1 %, l'attaque sur les
pertes sépare le modèle original du réentraînement d'environ 0,02 d'AUC. La différence
appariée exclut 0 sur les trois graines du portable de mesure (`mvp.md`), mais elle est trop
petite pour distinguer les méthodes ; un résultat de population nul sur un seul modèle dit
donc peu de chose. Moyennée sur les ensembles de 16 modèles de E4, la même attaque sépare
chaque méthode du réentraînement. Le TPR à 1 % de FPR reste partout au niveau du hasard ou
en dessous (0,000 sur les forget sets atypiques).

**La validité de l'indicateur est descriptive**. La lecture de H7b (« positive ») a été
fixée après avoir vu les courbes (0017). Un compteur de pas fait aussi bien sur la plupart
des trajectoires. La bande de H7a pour E1 provient de E5 à 1 % aléatoire, exécuté dans le
cloud : la bande est fixée par la tolérance de permutation, qui, pour l'AUC, dépend de la
taille des strates plutôt que du modèle. La puissance à 50-250 exemples utilise la tolérance
propre du modèle évalué, puisque E5 n'a aucun run à ces tailles.

**L'indicateur lit un modèle cassé comme apparié** (`h7b_validity.md`). Sur les 12 runs
divergés de SCRUB, son écart vaut 0 à la précision flottante près avec l'AUC, et exactement
la bande avec la statistique de queue, les deux à l'intérieur de la bande ; seul le
garde-fou d'utilité arrête MRS. C'est une limite de la règle gelée, signalée plutôt que
modifiée.

**Machines.** E1, E2 et E3 ont tourné sur le portable de mesure, E4 et E5 à 1 % dans le
cloud. E5 à 5 % et 10 % a tourné avec E2 sur le portable de mesure, si bien que le verdict
de E5 sur toutes les conditions mélange les machines (1 % aléatoire depuis le cloud, les
cinq cellules de E2 depuis le portable). Les verdicts par graine à 1 % diffèrent selon la
machine (l'intervalle du W1 brut de NegGrad+ exclut 0 sur deux graines du cloud et sur
aucune de celles du portable) ; les résultats par graine sont donc donnés avec leur machine.
Les figures ne sont identiques à l'octet près que sur la même machine.

# 7. Conclusion


Lorsque la décision 0020 a modifié un nombre, la valeur postérieure à 0020 vient en premier
et l'ancienne suit entre parenthèses.

## Ce que nous voulions faire

Nous avons cherché à savoir si une méthode itérative de désapprentissage peut décider quand
s'arrêter sans modèle réentraîné au déploiement, et nous avons testé une réponse face à des
oracles de réentraînement. L'**arrêt par références appariées (MRS)** compare les pertes du
forget set à celles d'exemples jamais vus de même classe et de même difficulté, et s'arrête
dès que l'écart reste dans une tolérance testée. Sa bande et son garde-fou de dérive sont
calibrés une seule fois sur une condition de développement, qui, elle, utilise bien un
modèle réentraîné ; rien dans la règle n'en utilise ensuite. Nous avons choisi un banc
d'essai assez petit pour réentraîner dans chaque condition, afin que chaque arrêt puisse
être audité. Le protocole, les hypothèses et le critère de succès ont été écrits avant les
runs confirmatoires. Certaines règles ont été modifiées ensuite, consignées avec le moment
de leur modification, plusieurs après avoir vu des données (0004-0007, 0009, 0013, 0015,
0017, 0019, 0020). Le run avec plafond à 4x est post hoc et exploratoire (0016), et SSD a
été ajoutée après les résultats principaux au titre de la clause de la
proposition sur les objectifs facultatifs (0018).

## Ce que nous avons trouvé

1. **MRS n'atteint pas son critère pré-enregistré.** Celui-ci n'est atteint ni à 1 %, ni
   sur les six conditions réunies, ni sur les quatre conditions non vues au gel
   (`e5_unseen_conditions.md`). Sur les six, le fine-tuning comble 49,7 % (41,2 %) de
   l'écart, juste sous la barre des 50 %, et NegGrad+ 46,5 % (44,4 %), tous deux avec plus
   de calcul que le budget fixe. Les raisons diffèrent selon la méthode et la taille :
   - **SCRUB, tel que réglé** (son passage max est inerte à 1 % et diverge au-delà, 0013,
     0015) : a divergé dans les 12 runs à 5 % et 10 % ; au-delà de 1 %, la règle a donc été
     exercée sur deux méthodes.
   - **Fine-tuning :** n'a presque rien à combler ; son écart entre budget fixe et oracle
     est sous le plancher de bruit de la graine dans 7 des 12 runs non vus.
   - **NegGrad+ à 1 % :** le garde-fou d'utilité termine la plupart des runs avant que la
     méthode n'atteigne le réentraînement.
   - **NegGrad+ au-delà de 1 % :** MRS récupère 89,1 % (86,7 %) de l'amélioration de
     l'oracle (un rapport de moyennes ; par run, 80 % (78 %) en moyenne, de -47 % à
     100 %), mais pour 19,2 % (18,9 %) d'un réentraînement, contre 8,3 % pour le budget
     fixe. Le budget transféré depuis 1 % est bien trop court, et toute règle qui fait
     mieux que lui doit dépenser davantage.

   Le retour arrière (à la manière de SCRUB+R) est la seconde moitié de H7c, et ne fait pas
   partie du critère. Sur les conditions non vues, le MRS de NegGrad+ finit plus près du
   réentraînement que le retour arrière (0,185 (0,186) contre 0,211), pour un calcul
   légèrement supérieur (19,2 % (18,9 %) contre 18,4 % d'un réentraînement). Pour le
   fine-tuning, MRS et le retour arrière sont à moins d'un plancher de bruit l'un de
   l'autre dans 10 runs sur 12, et MRS utilise plus de calcul.

   L'endroit où MRS s'arrête lorsque le plafond ne contraint plus est la question
   exploratoire de 0016 (`x0016_exploratory.md`).
2. **L'indicateur derrière MRS fait une partie de son travail**.
   - Il place les 18 modèles originaux non modifiés du côté « encore membre » et 34 des 36
     tirages réentraînés dans sa bande. Cela atteint les 90 % de H7a en estimation
     ponctuelle, pas en intervalle de confiance (IC à 95 % : 81-99 %), et seulement une fois exclues les
     bandes des runs divergés, une règle fixée après avoir vu les données (0019 ; 28 sur 36
     sinon).
   - Sa puissance baisse avec la taille d'une demande aléatoire : 17-30 % des modèles
     originaux sont détectés à 50 exemples, contre tous à 500 ou plus.
   - Son écart diminue à mesure que les points de contrôle approchent le réentraînement,
     sur 49 des 51 trajectoires. Mais un compteur de pas ordonne aussi bien la plupart des
     trajectoires ; l'indicateur apporte une information d'ordre surtout là où une méthode
     fait du sur-oubli (descriptif, 0017).
   - Il lit un modèle divergé comme apparié ; seul le garde-fou d'utilité arrête MRS dans
     ce cas.
3. **Ici, pour le fine-tuning et NegGrad+, l'appariement par difficulté était nécessaire sur
   les suppressions atypiques.** Sans lui, l'indicateur compare des exemples difficiles du
   forget set à des exemples typiques jamais vus. Il arrête alors chaque run atypique à sa
   première vérification (E5, confirmatoire : les 12 runs à 5 % et 10 % atypiques) et, dans
   H7a, lit le modèle non modifié comme ayant déjà oublié et n'accepte aucun modèle
   réentraîné. Avec lui, MRS continue à 5 % et 10 % atypiques et y comble 91,6 % (88,9 %)
   de l'écart de NegGrad+. À 1 % atypique, vu avant le gel, le garde-fou d'utilité termine
   le bras de NegGrad+ apparié par difficulté avant l'oracle (-580 % (-742 %) en rapport de
   moyennes, `e5_atypical.md`). Cela avait été prédit avant toute donnée (H7d).
4. **Proche en moyenne ne veut pas dire oublié.** À 1 % aléatoire, le modèle unique de
   NegGrad+ est dans le plancher de bruit réentraînement contre réentraînement sur la
   distribution des pertes du forget set, sur les trois graines du portable de mesure. Sur
   des ensembles de 16 modèles, un test par exemple le détecte encore, et aucune méthode
   n'atteint le réentraînement exemple par exemple (E4, `e4_intervals.md`). La proximité
   d'un seul modèle n'est donc pas une preuve suffisante d'oubli. Sur les mêmes ensembles,
   l'attaque de population sur les pertes sépare elle aussi chaque méthode du
   réentraînement et laisse une part similaire de l'écart du modèle original pour le
   fine-tuning et NegGrad+ ; la prédiction de RQ4 (les attaques de population rapportent
   moins) n'est donc pas étayée ici (`e4_ensembles_population.md`). Sur les forget sets
   atypiques, le modèle original est 4-5 fois plus loin du réentraînement que sur des
   forget sets aléatoires de même taille, et chaque méthode y laisse plus de résidu.
5. **Le pipeline reconnaît un désapprentissage quasi exact quand il se produit.** Pour la
   régression logistique, un pas de Newton comble 89-96 % de la distance à l'optimum exact
   réentraîné. Son coût croît avec la demande, comme prédit (E3).
6. **SSD, la méthode facultative (0018), est peu coûteuse mais casse le modèle sur les
   suppressions difficiles** (`e2_grid.md`). Au réglage choisi sur la condition dev, elle coûte 5,1-6,1 %
   d'un réentraînement, comme prédit avant les runs, mais elle effondre le modèle sur les
   9 runs atypiques (précision de test 0,11-0,34). Elle est hors de MRS et du critère 7.5.

## Toutes les hypothèses pré-enregistrées

Les questions de recherche et les hypothèses du protocole, chacune avec son verdict tel que
le donne la section qui la mesure (liste de contrôle des affirmations, point 1). « Non
étayée » et « non concluante » sont des résultats, rapportés avec le même poids.

| Hypothèse | Verdict | Où |
| --- | --- | --- |
| RQ1 : à 1 % aléatoire, NegGrad+ et SCRUB ramènent l'appartenance de population au niveau du modèle réentraîné, le fine-tuning non | **non étayée** sur les ensembles de 16 modèles de E4 (aucune méthode n'atteint l'AUC du modèle réentraîné) ; **non concluante** sur les modèles uniques (E1) | section 5.1 |
| RQ2 : sur les données de test, les méthodes sont dans le plancher de bruit ; sur le forget set, elles ne le sont pas | **étayée sur le forget set** (exceptions à 1 % aléatoire) ; **non concluante sur les données de test**, sauf SCRUB à 1 % aléatoire | section 5.1 |
| RQ3 : la perte de précision de test croît avec la taille et est maximale pour les méthodes fondées sur la montée de gradient | **non étayée** pour le fine-tuning et NegGrad+ aux budgets transférés ; SCRUB s'effondre à 5 % et 10 % (0015) | section 5.1 |
| RQ4 : les attaques de population rapportent moins de signal résiduel que les tests par exemple sur ensembles de modèles | **non étayée** sur les mêmes modèles de E4 | section 5.1 |
| RQ5 : faible coût à 1 %, avantage qui diminue ; Newton n'est rentable qu'avec une hessienne précalculée | **étayée**, pour les deux moitiés | section 5.2 |
| RQ6 : les forget sets atypiques laissent plus de signal résiduel que les aléatoires | **étayée** par l'excès apparié sur chaque graine ; plus faible en unités de plancher de bruit | section 5.1 |
| RQ7 : MRS finit plus près de l'oracle qu'un budget transféré, surtout sur les forget sets atypiques | **mitigée** : oui au-delà de 1 %, surtout sur les forget sets atypiques pour NegGrad+ ; non à 1 % pour NegGrad+ et SCRUB | section 5.3 |
| H3 : un pas de Newton comble au moins 90 % de la distance et réduit le gradient 10x à 1 % aléatoire | **atteint** sur les graines 0-2 (93,9-97,9 %, 22,5-34,0x) ; seuils révisés post hoc (0004) | `e3_sizes.md` |
| H7a : l'indicateur accepte au moins 90 % des tirages réentraînés et rejette le modèle original | **atteint en estimation ponctuelle, pas en intervalle de confiance**, sous une règle de bande fixée après les données (0019) | section 5.3 |
| H7b : \|g\| est corrélé en rang avec la distance au réentraînement | **descriptive** (0017) : oui sur 49 des 51 trajectoires, mais un compteur de pas fait presque aussi bien | section 5.3 |
| H7c : MRS bat le budget transféré sans plus de calcul (critère 7.5) | **non étayée** : NON ATTEINT à 1 %, sur les six conditions et sur les quatre non vues | section 5.3 |
| H7d : l'appariement par classe seule s'arrête trop tôt sur les forget sets atypiques ; l'appariement par difficulté corrige cela | **étayée** par les décisions de E5 sur des données non vues | section 5.3 |

## Ce que cela signifie

Une règle d'arrêt sans réentraînement demande plus qu'un indicateur qui ordonne les points
de contrôle. Sur ce banc d'essai, le verdict a été décidé par la façon dont les budgets se
transfèrent d'une taille de suppression à l'autre et par un garde-fou d'utilité qui
contraint en premier, plus que par l'indicateur. Une règle jugée sur « pas plus de calcul
qu'un budget fixe » ne peut gagner que là où ce budget est à peu près juste. Toute version
future devrait aussi être évaluée face à une baseline sans budget. H7a atteint son seuil de
90 % en estimation ponctuelle seulement, selon une règle de bande fixée après les données
(0019), si bien que la question de savoir si l'indicateur est assez calibré pour bien
s'arrêter seul reste ouverte.

Cet indicateur distingue rarement les petites demandes de suppression aléatoires du
réentraînement (puissance statistique : 42 % des modèles originaux à 50 exemples dans
l'étude dev, 0007 ; 17-30 % sur les forget sets aléatoires dans H7a ; Yang & Yeung 2026
donnent une limite voisine, combinatoire, pour les tests de rang exacts). Le test de niveau
population sur un seul modèle sous-estime ce qui reste, et c'est pourquoi nous avons audité
chaque arrêt face au réentraînement ; moyennée sur des ensembles de 16 modèles, la même
attaque a détecté chaque méthode. Ce sont des résultats empiriques sur Fashion-MNIST, un
petit CNN et trois méthodes. Aucun résultat ici n'est une garantie formelle d'oubli pour un
réseau de neurones, et rien ici n'est un énoncé sur la conformité légale.

## Travaux futurs

- Arrêter avec la même règle une quatrième méthode qui s'entraîne vers des références mises
  de côté (Reference-Guided MU), pour tester l'indépendance vis-à-vis de la méthode au-delà
  des méthodes étudiées ici.
- Remplacer « pas plus de calcul que le budget transféré » par un budget qui tient compte de
  la taille, et retester le critère là où le budget n'est pas la contrainte active.
- Ajouter une vérification de perte non finie en amont de l'indicateur, afin qu'un modèle
  divergé ne soit jamais lu comme apparié.
- Répéter l'étude sur un jeu de données où les modèles original et réentraîné diffèrent
  davantage sur les points du forget set (Mavrothalassitis et al. 2025).

# Annexe A. D'où vient chaque nombre {-}

Chaque nombre de ce rapport est lu dans un résumé que le code génère à partir des résultats
stockés, jamais saisi à la main. Le dépôt est `github.com/Hiba-elouazi/forgetme`.

- **Résumés.** Les noms de fichiers entre accents graves (`e2_grid.md`, `e4_intervals.md`,
  `e5_unseen_conditions.md`, `h7a_calibration.md`, etc.) sont les résumés de
  `results/summary/`. Chacun est reconstruit, avec toutes les figures, à partir du stockage
  de résultats versionné `results/results.parquet` par une seule commande, sans aucun
  modèle ni entraînement : `python -m forgetme.reporting.build`. Un clone neuf de 93a9a29 a
  reconstruit le 2 novembre les 39 résumés à l'identique en environ 17 s ; vérifié de
  nouveau sur e82c8e8 le 3 novembre, chaque résumé Markdown est identique.
- **Protocole et décisions.** Le protocole gelé est `docs/protocol.md` (signé le 28 octobre,
  gelé le 29 octobre). Chaque changement ultérieur est une décision numérotée dans
  `docs/decisions/`, listée en annexe B, avec le moment où elle a été prise par rapport aux
  données.
- **Runs.** Chaque run échoué, interrompu ou remplacé est listé dans `docs/runs-log.md`, avec
  l'endroit où ses lignes sont conservées.
- **Environnement.** `results/summary/environments.md` liste, pour chaque ligne stockée qui
  l'enregistre, le système d'exploitation, le processeur, les versions de Python et de
  PyTorch et le nombre de threads. Les lignes de E1, E2 et E3 enregistrent le portable de
  mesure (Windows 11, Intel Core family 6 model 142, Python 3.12.10, PyTorch 2.14.1 CPU,
  4 threads), dont les versions des paquets sont dans
  `results/environment/timing-laptop.txt` ; les sources qui n'enregistrent aucun
  environnement (réglage, E4, les bras et les courbes de E5) y sont listées par leur nom
  plutôt que de s'en voir attribuer un.
- **Graines.** Chaque run est initialisé par une graine ; la même graine donne des résultats
  identiques au bit près sur la même machine et avec le même nombre de threads.

# Annexe B. Décisions {-}

| Décision | Objet |
| --- | --- |
| 0001 | Interfaces des modules |
| 0002 | Budget de calcul (jalon G0) |
| 0003 | La boucle itérative de désapprentissage et son budget |
| 0004 | Réglages de G0, L2 de la régression logistique et critère d'acceptation de Newton |
| 0005 | Le jalon G1 échoue tel qu'il est écrit ; le signal est dans la queue |
| 0006 | Métrique principale W1 au lieu de KS ; réglages ajustés sur la condition dev |
| 0007 | Indicateur de MRS : l'AUC stratifiée avec appariement par classe x difficulté |
| 0008 | Bras d'arrêt de E5 et calibration des règles de MRS |
| 0009 | Recalibration du garde-fou de dérive, et façon dont la « moyenne » est calculée |
| 0010 | Métrique principale W1 de log(1 + loss), amendant 0006 |
| 0011 | Les budgets de E4 se transfèrent en époques sur l'ensemble conservé |
| 0012 | Analyses de sensibilité déclarées au gel |
| 0013 | Le passage max de SCRUB couvre tout le forget set ; SCRUB réglé à nouveau sur la condition dev |
| 0014 | E3 à 5 % et 10 % aléatoires (coût et proximité de la suppression de Newton en fonction de la taille du forget set) |
| 0015 | Le passage max réglé de SCRUB diverge à 5 % et 10 % ; les runs divergés sont comptés, jamais écartés |
| 0016 | Exploratoire, post hoc : NegGrad+ à 5 % et 10 % avec un plafond à 4x |
| 0017 | H7b est rapportée de façon descriptive, à côté d'une baseline d'horloge ; sa moitié E4 spécifiée avant d'être mesurée |
| 0018 | SSD comme méthode facultative, après que le jalon G3 a été atteint tôt |
| 0019 | Bande de H7a : comment se combinent les bandes des runs de méthode d'une condition, et un run divergé n'en a pas |
| 0020 | Le garde-fou d'utilité se déclenche pour plus de 1 point, comme écrit ; l'arrondi flottant le faisait se déclencher à exactement 1 |
