# Evaluation Report

## Summary

- **n_in_domain**: 5
- **n_out_of_domain**: 2
- **hit_at_k**: 0.4
- **mrr**: 0.4
- **context_precision**: 0.08
- **faithfulness**: 0.7
- **answer_relevance**: 0.794
- **answer_similarity_to_reference**: 0.824
- **incorrect_refusal_rate**: 0
- **correct_refusal_rate**: 1

## Per-question results

### [in_domain] What is the outlook for Leigh's Disease ?
- answer: According to passage [1], the prognosis for individuals with Leigh's disease is poor, especially those who lack mitochondrial complex IV activity or have pyruvate dehydrogenase deficiency. However, those with partial deficiencies may live to be 6 or 7 years of age, and some have survived to their mi
- top_source: Leigh's Disease
- hit_at_k: True
- mrr: 1.0
- context_precision: 0.2
- faithfulness: 0.75
- answer_relevance: 0.7329142507464297
- answer_similarity_to_reference: 0.8802628961652175
- incorrect_refusal: False

### [in_domain] what research (or clinical trials) is being done for Laryngeal Cancer ?
- answer: According to the context passages, various research and clinical trials are being conducted for Laryngeal Cancer, including:

* Testing new treatments such as radiation therapy, chemotherapy, radiosensitizers, and chemoprevention ([3])
* Evaluating the effectiveness of different treatment combinatio
- top_source: Laryngeal Cancer
- hit_at_k: False
- mrr: 0.0
- context_precision: 0.0
- faithfulness: 0.75
- answer_relevance: 0.7921180319492914
- answer_similarity_to_reference: 0.7952670979282194
- incorrect_refusal: False

### [in_domain] How to diagnose Adult Non-Hodgkin Lymphoma ?
- answer: According to passage [1], tests that examine the body and lymph system are used to help detect and diagnose adult non-Hodgkin lymphoma. The specific tests mentioned include a complete blood count (CBC) with differential, which is a procedure in which a sample of blood is drawn and checked for the nu
- top_source: Adult Non-Hodgkin Lymphoma
- hit_at_k: False
- mrr: 0.0
- context_precision: 0.0
- faithfulness: 0.75
- answer_relevance: 0.7442276520857237
- answer_similarity_to_reference: 0.8235818458941276
- incorrect_refusal: False

### [in_domain] What is (are) Alcohol Use and Older Adults ?
- answer: Alcohol Use and Older Adults refers to a topic that discusses the effects of alcohol on older adults, including how they respond to treatment, the importance of finding age-specific support groups, and the need for healthcare professionals to be aware of potential interactions between alcohol and me
- top_source: Alcohol Use and Older Adults
- hit_at_k: False
- mrr: 0.0
- context_precision: 0.0
- faithfulness: 0.75
- answer_relevance: 0.8997909408136232
- answer_similarity_to_reference: 0.7063283932859088
- incorrect_refusal: False

### [in_domain] How to diagnose Gastroparesis ?
- answer: To diagnose Gastroparesis, a physical exam, medical history, blood tests, tests to rule out blockage or structural problems in the GI tract, and gastric emptying tests are performed. Gastric emptying tests may include:

* Upper GI series: an x-ray test that uses contrast material to visualize the sm
- top_source: Gastroparesis
- hit_at_k: True
- mrr: 1.0
- context_precision: 0.2
- faithfulness: 0.5
- answer_relevance: 0.8014209164138231
- answer_similarity_to_reference: 0.9152195402053149
- incorrect_refusal: False

### [out_of_domain] What is the best programming language for web development?
- answer: I don't have enough verified information to answer that question. The provided context passages are related to medical topics and do not discuss programming languages or web development.
- top_source: Pompe Disease
- correctly_refused: True

### [out_of_domain] How do I change a flat tire on my car?
- answer: I don't have enough verified information to answer that question. The provided context passages are related to type 2 diabetes prevention and management, bladder control, and general health tips, but they do not contain any information about changing a flat tire or automotive maintenance.
- top_source: Am I at Risk for Type 2 Diabetes? Taking Steps to Lower Your Risk of Getting Diabetes
- correctly_refused: True
