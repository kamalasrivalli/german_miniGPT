import json
import random

random.seed(42)

OUTPUT = "data/german_tutor_large.jsonl"

examples = []


def add(instruction, response):
    examples.append({
        "instruction": instruction,
        "response": response
    })


# ============================================================
# 1. GRAMMAR CONCEPTS
# ============================================================

grammar = {
    "weil": [
        "Im Nebensatz mit 'weil' steht das konjugierte Verb am Ende.",
        "Beispiel: Ich bleibe zu Hause, weil es regnet.",
    ],

    "obwohl": [
        "Mit 'obwohl' beschreibt man einen Gegensatz.",
        "Beispiel: Obwohl es regnet, gehe ich spazieren.",
    ],

    "dass": [
        "Mit 'dass' beginnt ein Nebensatz. Das Verb steht am Ende.",
        "Beispiel: Ich weiß, dass er heute kommt.",
    ],

    "wenn": [
        "'Wenn' kann eine Bedingung oder eine wiederholte Situation ausdrücken.",
        "Beispiel: Wenn ich Zeit habe, lerne ich Deutsch.",
    ],

    "damit": [
        "'Damit' beschreibt einen Zweck.",
        "Beispiel: Ich lerne Deutsch, damit ich besser kommunizieren kann.",
    ],

    "ob": [
        "'Ob' wird häufig bei indirekten Ja/Nein-Fragen verwendet.",
        "Beispiel: Ich weiß nicht, ob er heute kommt.",
    ],

    "bevor": [
        "'Bevor' beschreibt, dass eine Handlung früher stattfindet.",
        "Beispiel: Bevor ich schlafe, lese ich ein Buch.",
    ],

    "nachdem": [
        "'Nachdem' beschreibt eine Handlung, die vorher abgeschlossen wurde.",
        "Beispiel: Nachdem ich gegessen hatte, ging ich spazieren.",
    ],
}


for word, explanations in grammar.items():

    for i in range(20):

        add(
            f"Was bedeutet '{word}'?",
            " ".join(explanations)
        )

        add(
            f"Wie benutzt man '{word}' im Deutschen?",
            " ".join(explanations)
        )

        add(
            f"Gib mir ein Beispiel mit '{word}'.",
            explanations[-1]
        )


# ============================================================
# 2. WORD ORDER
# ============================================================

sentences = [

    (
        "Ich lerne Deutsch, weil ich in Deutschland lebe.",
        "Im Nebensatz mit 'weil' steht das Verb 'lebe' am Ende."
    ),

    (
        "Obwohl es regnet, gehe ich spazieren.",
        "Im Nebensatz steht 'regnet' am Ende. Im Hauptsatz steht 'gehe' auf Position zwei."
    ),

    (
        "Ich weiß, dass sie heute kommt.",
        "Im dass-Satz steht das Verb 'kommt' am Ende."
    ),

    (
        "Wenn ich Zeit habe, lerne ich Deutsch.",
        "Im wenn-Satz steht 'habe' am Ende."
    ),

    (
        "Morgen gehe ich zur Arbeit.",
        "Das konjugierte Verb 'gehe' steht auf Position zwei."
    ),

    (
        "Heute lerne ich neue Wörter.",
        "Obwohl 'Heute' am Satzanfang steht, bleibt das Verb auf Position zwei."
    ),
]


for sentence, explanation in sentences:

    for _ in range(25):

        add(
            f"Erkläre die Wortstellung: {sentence}",
            explanation
        )

        add(
            f"Warum steht das Verb so in diesem Satz: {sentence}",
            explanation
        )


# ============================================================
# 3. CASES
# ============================================================

cases = [

    (
        "Ich sehe den Mann.",
        "Nach 'sehen' steht hier der Akkusativ: 'den Mann'."
    ),

    (
        "Ich helfe dem Mann.",
        "Nach 'helfen' steht der Dativ: 'dem Mann'."
    ),

    (
        "Ich gebe meiner Tochter ein Buch.",
        "'Meiner Tochter' steht im Dativ. 'Ein Buch' steht im Akkusativ."
    ),

    (
        "Ich fahre mit dem Bus.",
        "Nach 'mit' steht immer der Dativ: 'dem Bus'."
    ),

    (
        "Ich spreche mit meiner Freundin.",
        "Nach 'mit' steht der Dativ: 'meiner Freundin'."
    ),

    (
        "Ich warte auf den Bus.",
        "Nach 'warten auf' steht der Akkusativ: 'den Bus'."
    ),

    (
        "Ich gehe in die Schule.",
        "Bei einer Bewegung zu einem Ort kann 'in' den Akkusativ verlangen."
    ),

    (
        "Ich bin in der Schule.",
        "Bei einem festen Ort steht nach 'in' der Dativ."
    ),
]


for sentence, explanation in cases:

    for _ in range(20):

        add(
            f"Welcher Kasus wird verwendet? {sentence}",
            explanation
        )

        add(
            f"Erkläre den Kasus in diesem Satz: {sentence}",
            explanation
        )


# ============================================================
# 4. SEPARABLE VERBS
# ============================================================

verbs = {

    "aufstehen":
        "Ich stehe jeden Morgen um sieben Uhr auf.",

    "einkaufen":
        "Ich kaufe heute im Supermarkt ein.",

    "anrufen":
        "Ich rufe meine Mutter heute Abend an.",

    "aufpassen":
        "Ich passe auf meine Tochter auf.",

    "mitbringen":
        "Ich bringe morgen einen Kuchen mit.",

    "zurückkommen":
        "Wir kommen im September zurück.",

    "anfangen":
        "Der Unterricht fängt um neun Uhr an.",

    "aufhören":
        "Der Unterricht hört um zwölf Uhr auf.",

    "abholen":
        "Ich hole meine Tochter von der Kita ab.",

    "ausgehen":
        "Wir gehen heute Abend aus.",
}


for verb, sentence in verbs.items():

    for _ in range(20):

        add(
            f"Bilde einen Satz mit '{verb}'.",
            sentence
        )

        add(
            f"Wie benutzt man das Verb '{verb}'?",
            f"'{verb}' ist ein trennbares Verb. Beispiel: {sentence}"
        )


# ============================================================
# 5. DABEI / DAVON / DARAUF
# ============================================================

pronouns = [

    (
        "Ich habe davon gehört.",
        "'Davon' bezieht sich hier auf etwas, von dem man gehört hat."
    ),

    (
        "Kannst du mir dabei helfen?",
        "'Dabei' bezieht sich hier auf eine Handlung oder Aufgabe."
    ),

    (
        "Ich freue mich darauf.",
        "'Darauf' bezieht sich auf etwas, das später passiert."
    ),

    (
        "Ich habe davon gelesen.",
        "'Davon' bedeutet hier ungefähr 'über diese Sache'."
    ),

    (
        "Ich brauche dabei deine Hilfe.",
        "'Dabei' bezieht sich auf die aktuelle Tätigkeit oder Situation."
    ),

    (
        "Ich warte darauf.",
        "'Darauf' bezieht sich auf etwas, auf das man wartet."
    ),
]


for sentence, explanation in pronouns:

    for _ in range(25):

        add(
            f"Was bedeutet 'dabei', 'davon' oder 'darauf' in diesem Satz? {sentence}",
            explanation
        )


# ============================================================
# 6. LASSEN
# ============================================================

lassen = [

    (
        "Ich lasse meine Tochter spielen.",
        "'Lassen' kann bedeuten, jemandem etwas zu erlauben."
    ),

    (
        "Ich lasse mein Auto reparieren.",
        "'Lassen' kann bedeuten, dass jemand anderes etwas für mich macht."
    ),

    (
        "Lass mich bitte in Ruhe.",
        "'Lassen' kann bedeuten, jemanden nicht zu stören."
    ),

    (
        "Ich lasse die Tür offen.",
        "'Lassen' kann bedeuten, etwas in einem bestimmten Zustand zu behalten."
    ),
]


for sentence, explanation in lassen:

    for _ in range(25):

        add(
            f"Erkläre 'lassen' in diesem Satz: {sentence}",
            explanation
        )

        add(
            f"Was bedeutet dieser Satz? {sentence}",
            explanation
        )


# ============================================================
# 7. EVERYDAY GERMAN
# ============================================================

everyday = [

    (
        "Wie sage ich, dass ich meine Tochter von der Kita abhole?",
        "Ich hole meine Tochter von der Kita ab."
    ),

    (
        "Wie sage ich, dass ich meine Handschuhe zu Hause vergessen habe?",
        "Ich habe meine Handschuhe zu Hause vergessen."
    ),

    (
        "Wie sage ich, dass ich etwas nicht verstanden habe?",
        "Ich habe das nicht verstanden."
    ),

    (
        "Wie frage ich höflich nach Hilfe?",
        "Könnten Sie mir bitte helfen?"
    ),

    (
        "Wie frage ich nach der Bedeutung eines Wortes?",
        "Was bedeutet dieses Wort?"
    ),

    (
        "Wie sage ich, dass ich später zurückkomme?",
        "Ich komme später zurück."
    ),

    (
        "Wie sage ich, dass ich mich auf das Wochenende freue?",
        "Ich freue mich auf das Wochenende."
    ),

    (
        "Wie frage ich, ob jemand Zeit hat?",
        "Hast du Zeit?"
    ),

    (
        "Wie sage ich, dass ich gestern zu Hause geblieben bin?",
        "Ich bin gestern zu Hause geblieben."
    ),

    (
        "Wie sage ich, dass ich etwas vergessen habe?",
        "Ich habe es vergessen."
    ),
]


for question, answer in everyday:

    for _ in range(30):
        add(question, answer)


# ============================================================
# 8. CORRECTION TASKS
# ============================================================

corrections = [

    (
        "Ich habe das in die erste Satz gemeint.",
        "Ich habe das im ersten Satz gemeint."
    ),

    (
        "Ich habe meine Handschuhe zu Hause vergisst.",
        "Ich habe meine Handschuhe zu Hause vergessen."
    ),

    (
        "Ich bin gestern nach Hause gegangen.",
        "Der Satz ist korrekt."
    ),

    (
        "Ich habe mit meiner Freundin gesprochen.",
        "Der Satz ist korrekt."
    ),

    (
        "Ich freue mich auf das Wochenende.",
        "Der Satz ist korrekt."
    ),

    (
        "Ich habe davon gehört.",
        "Der Satz ist korrekt."
    ),

    (
        "Kannst du mir dabei helfen?",
        "Der Satz ist korrekt."
    ),
]


for sentence, correction in corrections:

    for _ in range(30):

        add(
            f"Korrigiere diesen Satz: {sentence}",
            f"Korrektur: {correction}"
        )


# ============================================================
# 9. TRANSLATION
# ============================================================

translations = [

    (
        "I forgot my gloves at home.",
        "Ich habe meine Handschuhe zu Hause vergessen."
    ),

    (
        "I am going to the supermarket tomorrow.",
        "Morgen gehe ich zum Supermarkt."
    ),

    (
        "I am learning German.",
        "Ich lerne Deutsch."
    ),

    (
        "I will come back in September.",
        "Ich komme im September zurück."
    ),

    (
        "I am waiting for the bus.",
        "Ich warte auf den Bus."
    ),

    (
        "I am going home.",
        "Ich gehe nach Hause."
    ),

    (
        "I helped my daughter.",
        "Ich habe meiner Tochter geholfen."
    ),

    (
        "I spoke with my friend.",
        "Ich habe mit meiner Freundin gesprochen."
    ),

    (
        "I don't understand this sentence.",
        "Ich verstehe diesen Satz nicht."
    ),

    (
        "Can you help me?",
        "Kannst du mir helfen?"
    ),
]


for english, german in translations:

    for _ in range(25):

        add(
            f"Übersetze ins Deutsche: {english}",
            german
        )


# ============================================================
# Remove exact duplicates
# ============================================================

unique = {}

for item in examples:

    key = (
        item["instruction"],
        item["response"]
    )

    unique[key] = item


examples = list(unique.values())

random.shuffle(examples)


# ============================================================
# Save
# ============================================================

with open(
    OUTPUT,
    "w",
    encoding="utf-8"
) as f:

    for item in examples:

        f.write(
            json.dumps(
                item,
                ensure_ascii=False
            )
            + "\n"
        )


print("=" * 60)
print("DATASET CREATED")
print("=" * 60)
print(f"Examples: {len(examples)}")
print(f"Saved to: {OUTPUT}")