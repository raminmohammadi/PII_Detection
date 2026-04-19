## PII Datasets

<!-- Add the following information for each data source
- Is this data appropriate for your users and use case?
- How was the data collected?
- Which transformations were applied to it?
- Do you need to augment it with additional data sources to be useful?
- Were any trade-offs and assumptions made when creating it?
- What are the data complicance standards and licensing information for the dataset?
- Does the dataset have any documentation, such as a Datacard?
-->

### 1. Board Twitter Corpus(BTC)

-  This data is appropriate for PII Detection as it includes few PII tags.
    -  NER tags list: [`O`, `B-PER`, `I-PER`, `B-ORG`, `I-ORG`, `B-LOC`, `I-LOC`]
-  This dataset is collected from [Hugging Face Datasets].(https://huggingface.co/datasets/GateNLP/broad_twitter_corpus).
  > A dataset of tweets collected over stratified times, places and social uses and is annotated for named entities by a combination of NLP experts and crowd workers.
-  Transformations:
   1. The NER tags are encoded with an `UNIFIED ENCODING SCHEMA`.
   2. Each datapoint(`sentence` or `document`) is saved as a json file with keys - `text`(string) and `ner_tags`(array).
-  Augmentation with additional data sources is required to include additional PII tags.
-  Tradeoffs/Assumptions:
   1. The data is pre-tokenized.
   2. The datapoints are independent sentences with no information of document ids.
- Licensing Information: Creative Commons Attribution 4.0 International (CC BY 4.0)
- [Datacard](https://huggingface.co/datasets/GateNLP/broad_twitter_corpus#dataset-card-for-broad_twitter_corpus), [Official Paper](https://aclanthology.org/C16-1111.pdf), [GitHub Repo](https://github.com/GateNLP/broad_twitter_corpus)

### 2. CoNLL-2003

-  This data is appropriate for PII Detection as it includes few PII tags.
    -  NER tags list: [`O`, `B-PER`, `I-PER`, `B-ORG`, `I-ORG`, `B-LOC`, `I-LOC`, `B-MISC`, `I-MISC`]
-  This dataset is collected from [Hugging Face Datasets](https://huggingface.co/datasets/conll2003).
  > A collection of news wire articles from the [Reuters Corpus](https://trec.nist.gov/data/reuters/reuters.html). The annotation has been done by people of the University of Antwerp.
  >
  > - Note: Another variant `CoNLLpp` exists, which is a corrected version of the `CoNLL2003` NER dataset where labels of 5.38% of the sentences in the test set have been manually corrected. 
-  Transformations:
   1. The NER tags are encoded with an `UNIFIED ENCODING SCHEMA`.
   2. Each datapoint(`sentence` or `document`) is saved as a json file with keys - `text`(string) and `ner_tags`(array).
-  Augmentation with additional data sources is required to include additional PII tags.
-  Tradeoffs/Assumptions:
   1. The data is pre-tokenized.
   2. The datapoints are independent sentences with no information of document ids.
- Licensing Information: [Please refer this](https://huggingface.co/datasets/conll2003#licensing-information)
- [Datacard](https://huggingface.co/datasets/conll2003#dataset-card-for-conll2003), [Official Paper](https://aclanthology.org/W03-0419/)

### 3. ontonotes-conll2012

-  This data is appropriate for PII Detection as it includes few PII tags.
   <details>
       <summary>NER tags list:</summary>
       [`O`, `B-PERSON`, `I-PERSON`, `B-NORP`, `I-NORP`, `B-FAC`, `I-FAC`, `B-ORG`, `I-ORG`, `B-GPE`, `I-GPE`, `B-LOC`, `I-LOC`, `B-PRODUCT`, `I-PRODUCT`, `B-DATE`, `I-DATE`, `B-TIME`, `I-TIME`, `B-PERCENT`, `I-PERCENT`, `B-MONEY`, `I-MONEY`, `B-QUANTITY`, `I-QUANTITY`, `B-ORDINAL`, `I-ORDINAL`, `B-CARDINAL`, `I-CARDINAL`, `B-EVENT`, `I-EVENT`, `B-WORK_OF_ART`, `I-WORK_OF_ART`, `B-LAW`, `I-LAW`, `B-LANGUAGE`, `I-LANGUAGE`]
   </details>
-  This dataset is collected from [Hugging Face Datasets](https://huggingface.co/datasets/conll2012_ontonotesv5).
  >An Extended version of [OntoNotesV5.0](https://catalog.ldc.upenn.edu/LDC2013T19) used in [CoNLL2012](https://aclanthology.org/W12-4501.pdf). The raw source of data is the [Mendeley Data repo](https://data.mendeley.com/datasets/zmycy7t9h9/2).
-  Transformations:
   1. The NER tags are encoded with an `UNIFIED ENCODING SCHEMA`.
   2. For, `datapoint_type = document`, each datapoint is saved as a json file with keys - `text`(string) and `ner_tags`(array).
   3. Each `datapoint_type = sentence`, each datapoint is saved as a json file with keys - `text`(string) and `ner_tags`(array).
-  Augmentation with additional data sources is required to include additional PII tags.
-  Tradeoffs/Assumptions:
   1. The data is pre-tokenized.
   2. The datapoints are independent documents.
   3. For `datapoint_type = sentence`, documents are split into sentences and assumed to be independent. 
- Licensing Information: Creative Commons Attribution 4.0 International (CC BY 4.0)
- [Datacard](https://huggingface.co/datasets/conll2012_ontonotesv5#dataset-structure), [Official Paper](https://aclanthology.org/W13-3516/)

### 4. CrossNER

-  This data is appropriate for PII Detection as it includes one PII tag.
   <details>
       <summary>NER tags list:</summary>
       [`O`, `B-academicjournal`, `I-academicjournal`, `B-album`, `I-album`, `B-algorithm`, `I-algorithm`, `B-astronomicalobject`, `I-astronomicalobject`, `B-award`, `I-award`, `B-band`, `I-band`, `B-book`, `I-book`, `B-chemicalcompound`, `I-chemicalcompound`, `B-chemicalelement`, `I-chemicalelement`, `B-conference`, `I-conference`, `B-country`, `I-country`, `B-discipline`, `I-discipline`, `B-election`, `I-election`, `B-enzyme`, `I-enzyme`, `B-event`, `I-event`, `B-field`, `I-field`, `B-literarygenre`, `I-literarygenre`, `B-location`, `I-location`, `B-magazine`, `I-magazine`, `B-metrics`, `I-metrics`, `B-misc`, `I-misc`, `B-musicalartist`, `I-musicalartist`, `B-musicalinstrument`, `I-musicalinstrument`, `B-musicgenre`, `I-musicgenre`, `B-organisation`, `I-organisation`, `B-person`, `I-person`, `B-poem`, `I-poem`, `B-politicalparty`, `I-politicalparty`, `B-politician`, `I-politician`, `B-product`, `I-product`, `B-programlang`, `I-programlang`, `B-protein`, `I-protein`, `B-researcher`, `I-researcher`, `B-scientist`, `I-scientist`, `B-song`, `I-song`, `B-task`, `I-task`, `B-theory`, `I-theory`, `B-university`, `I-university`, `B-writer`, `I-writer`]
   </details>
-  This dataset is collected from [Hugging Face Datasets](https://huggingface.co/datasets/DFKI-SLT/cross_ner).
  >CrossNER is a fully-labeled collected of named entity recognition (NER) data spanning over five diverse domains (Politics, Natural Science, Music, Literature, and Artificial Intelligence) with specialized entity categories for different domains.
-  Transformations:
   1. The NER tags are encoded with an `UNIFIED ENCODING SCHEMA`.
   2. Each datapoint(`sentence` or `document`) is saved as a json file with keys - `text`(string) and `ner_tags`(array).
-  Augmentation with additional data sources is required to include additional PII tags.
-  Tradeoffs/Assumptions:
   1. It has only one PII tag and others are non-PII tags.
   2. The data is pre-tokenized.
   3. The datapoints are independent sentences.
- Licensing Information: MIT license
- [Datacard](https://huggingface.co/datasets/DFKI-SLT/cross_ner#dataset-card-for-crossre), [Official Paper](https://arxiv.org/abs/2012.04373), [Official GitHub Repo](https://github.com/zliucr/CrossNER/tree/main)


### 5. Few-NERD

-  This data is appropriate for PII Detection as it includes few PII tags.
    -  NER tags list: [`O`, `art`, `building`, `event`, `location`, `organization`, `other`, `person`, `product`]
-  This dataset is collected from [Hugging Face Datasets](https://huggingface.co/datasets/DFKI-SLT/few-nerd/blob/main/few-nerd.py).
  > [Few-NERD](https://ningding97.github.io/fewnerd/) is a large-scale, fine-grained manually annotated named entity recognition dataset, which contains 8 coarse-grained types, 66 fine-grained types, 188,200 sentences, 491,711 entities and 4,601,223 tokens.
-  Transformations:
   1. The NER tags are encoded with an `UNIFIED ENCODING SCHEMA`.
   2. Each datapoint(`sentence` or `document`) is saved as a json file with keys - `text`(string) and `ner_tags`(array).
   3. The tags are not in IOB2 format. They are encoded assuming 'B-' notation.
-  Augmentation with additional data sources is required to include additional PII tags.
-  Tradeoffs/Assumptions:
   1. The data is pre-tokenized.
   2. The datapoints are independent sentences with no information of document ids.
   3. The tags are not in IOB2 format. They are encoded assuming `B-` notation.
- Licensing Information: CC BY-SA 4.0 license 
- [Datacard](https://huggingface.co/datasets/DFKI-SLT/few-nerd#dataset-card-for-few-nerd), [Official Paper](https://aclanthology.org/2021.acl-long.248/), [Official GitHub Repo](https://github.com/thunlp/Few-NERD#few-nerd-dataset)

## 6. FIN

-  This data is appropriate for PII Detection as it includes few PII tags.
    -  NER tags list: [`O`, `B-PER`, `B-LOC`, `B-ORG`, `B-MISC`, `I-PER`, `I-LOC`, `I-ORG`, `I-MISC`]
-  This dataset is collected from [Hugging Face Datasets](https://huggingface.co/datasets/tner/fin).
  > A dataset of financial agreements made public through U.S. Security and Exchange Commission (SEC) filings. Eight
documents (totalling 54,256 words) were randomly selected for manual annotation.
-  Transformations:
   1. The NER tags are encoded with an `UNIFIED ENCODING SCHEMA`.
   2. Each datapoint(`sentence` or `document`) is saved as a json file with keys - `text`(string) and `ner_tags`(array).
-  Augmentation with additional data sources is required to include additional PII tags.
-  Tradeoffs/Assumptions:
   1. The data is pre-tokenized.
   2. The datapoints are independent sentences with no information of document ids.
- Licensing Information: MIT license 
- [Datacard](https://huggingface.co/datasets/tner/fin#dataset-card-for-tnerfin), [Official Paper](https://aclanthology.org/U15-1010.pdf)

## 7. MAPA

-  This data is very appropriate for PII Detection as it includes a **good number of PII tags.**
    -  NER tags list: [`O`, `B-ORGANISATION`, `I-ORGANISATION`, `B-ADDRESS`, `I-ADDRESS`, `B-DATE`, `I-DATE`, `B-PERSON`, `I-PERSON`, `B-AMOUNT`, `I-AMOUNT`, `B-TIME`, `I-TIME`]
-  This dataset is collected from [Hugging Face Datasets](https://huggingface.co/datasets/joelito/mapa).
  > The dataset consists of 12 documents (9 for Spanish due to parsing errors) taken from EUR-Lex, a multilingual corpus of court decisions and legal dispositions in the 24 official languages of the European Union.
-  Transformations:
   1. Only English data is used.
   2. The NER tags are encoded with an `UNIFIED ENCODING SCHEMA`.
   3. Each datapoint(`sentence` or `document`) is saved as a json file with keys - `text`(string) and `ner_tags`(array).
-  Augmentation with additional data sources is required to include additional PII tags.
-  Tradeoffs/Assumptions:
   1. The data is pre-tokenized.
   2. The datapoints are independent sentences with no information of document ids.
- Licensing Information: Creative Commons Attribution 4.0 International (CC BY 4.0)
- [Datacard](https://huggingface.co/datasets/joelito/mapa#dataset-card-for-multilingual-european-datasets-for-sensitive-entity-detection-in-the-legal-domain), [Official Paper](http://www.lrec-conf.org/proceedings/lrec2022/pdf/2022.lrec-1.400.pdf)

## 8. MultiNERD

-  This data is appropriate for PII Detection as it includes few PII tags.
   <details>
       <summary>NER tags list:</summary>
       [`O`, `B-PER`, `I-PER`, `B-LOC`, `I-LOC`, `B-ORG`, `I-ORG`, `B-ANIM`, `I-ANIM`, `B-BIO`, `I-BIO`, `B-CEL`, `I-CEL`, `B-DIS`, `I-DIS`, `B-EVE`, `I-EVE`, `B-FOOD`, `I-FOOD`, `B-INST`, `I-INST`, `B-MEDIA`, `I-MEDIA`, `B-PLANT`, `I-PLANT`, `B-MYTH`, `I-MYTH`, `B-TIME`, `I-TIME`, `B-VEHI`, `I-VEHI`, `B-SUPER`, `I-SUPER`, `B-PHY`, `I-PHY`]
   </details>
-  This dataset is collected from [Hugging Face Datasets](https://huggingface.co/datasets/tner/multinerd).
  > A novel dataset that covers 10 languages, 15 NER categories and 2 textual genres which includes the domains Wikipedia and WikiNews.
-  Transformations:
   1. The NER tags are encoded with an `UNIFIED ENCODING SCHEMA`.
   2. Each datapoint(`sentence` or `document`) is saved as a json file with keys - `text`(string) and `ner_tags`(array).
-  Augmentation with additional data sources is required to include additional PII tags.
-  Tradeoffs/Assumptions:
   1. The data is pre-tokenized.
   2. The datapoints are independent sentences with no information of document ids.
   3. This dataset includes only a `Test` split.
- Licensing Information: MIT license 
- [Datacard](https://huggingface.co/datasets/tner/multinerd#dataset-card-for-tnermultinerd), [Official Paper](https://aclanthology.org/2022.findings-naacl.60/)

  
## 9. Polyglot-NER

-  This data is appropriate for PII Detection as it includes few PII tags.
    -  NER tags list:[`O`, `LOC`, `ORG`, `PER`]
-  This dataset is collected from [Hugging Face Datasets](https://huggingface.co/datasets/polyglot_ner).
  > A training dataset automatically generated from Wikipedia and Freebase. 
-  Transformations:
   1. Only English data is used.
   2. The NER tags are encoded with an `UNIFIED ENCODING SCHEMA`.
   3. Each datapoint(`sentence` or `document`) is saved as a json file with keys - `text`(string) and `ner_tags`(array).
-  Augmentation with additional data sources is required to include additional PII tags.
-  Tradeoffs/Assumptions:
   1. The data is pre-tokenized.
   2. The datapoints are independent sentences with no information of document ids.
   3. This dataset includes only a `Train` split.
   4. The NER tags are not in IOB2 notation. All are encoded assuming `B-` notation.
- Licensing Information: MIT license 
- [Datacard](https://huggingface.co/datasets/polyglot_ner#dataset-card-for-polyglot-ner), [Official Site](https://sites.google.com/site/rmyeid/projects/polylgot-ner)

## 10. Privy
-  This data is very appropriate for PII Detection as it includes high number of PII tags.
   <details>
    <summary>NER tags list:</summary>
    [`O`, `B-O`, `I-O`, `L-O`, `U-O`, `B-PERSON`, `I-PERSON`, `L-PERSON`, `U-PERSON`, `B-LOCATION`, `I-LOCATION`, `L-LOCATION`, `U-LOCATION`, `B-ORGANIZATION`, `I-ORGANIZATION`, `L-ORGANIZATION`, `U-ORGANIZATION`, `B-NRP`, `I-NRP`, `L-NRP`, `U-NRP`, `B-DATE_TIME`, `I-DATE_TIME`, `L-DATE_TIME`, `U-DATE_TIME`, `B-CREDIT_CARD`, `I-CREDIT_CARD`, `L-CREDIT_CARD`, `U-CREDIT_CARD`, `B-URL`, `I-URL`, `L-URL`, `U-URL`, `B-IBAN_CODE`, `I-IBAN_CODE`, `L-IBAN_CODE`, `U-IBAN_CODE`, `B-US_BANK_NUMBER`, `I-US_BANK_NUMBER`, `L-US_BANK_NUMBER`, `U-US_BANK_NUMBER`, `B-PHONE_NUMBER`, `I-PHONE_NUMBER`, `L-PHONE_NUMBER`, `U-PHONE_NUMBER`, `B-US_SSN`, `I-US_SSN`, `L-US_SSN`, `U-US_SSN`, `B-US_PASSPORT`, `I-US_PASSPORT`, `L-US_PASSPORT`, `U-US_PASSPORT`, `B-US_DRIVER_LICENSE`, `I-US_DRIVER_LICENSE`, `L-US_DRIVER_LICENSE`, `U-US_DRIVER_LICENSE`, `B-US_LICENSE_PLATE`, `I-US_LICENSE_PLATE`, `L-US_LICENSE_PLATE`, `U-US_LICENSE_PLATE`, `B-IP_ADDRESS`, `I-IP_ADDRESS`, `L-IP_ADDRESS`, `U-IP_ADDRESS`, `B-US_ITIN`, `I-US_ITIN`, `L-US_ITIN`, `U-US_ITIN`, `B-EMAIL_ADDRESS`, `I-EMAIL_ADDRESS`, `L-EMAIL_ADDRESS`, `U-EMAIL_ADDRESS`, `B-TITLE`, `I-TITLE`, `L-TITLE`, `U-TITLE`, `B-COORDINATE`, `I-COORDINATE`, `L-COORDINATE`, `U-COORDINATE`, `B-IMEI`, `I-IMEI`, `L-IMEI`, `U-IMEI`, `B-PASSWORD`, `I-PASSWORD`, `L-PASSWORD`, `U-PASSWORD`, `B-LICENSE_PLATE`, `I-LICENSE_PLATE`, `L-LICENSE_PLATE`, `U-LICENSE_PLATE`, `B-CURRENCY`, `I-CURRENCY`, `L-CURRENCY`, `U-CURRENCY`, `B-FINANCIAL`, `I-FINANCIAL`, `L-FINANCIAL`, `U-FINANCIAL`, `B-ROUTING_NUMBER`, `I-ROUTING_NUMBER`, `L-ROUTING_NUMBER`, `U-ROUTING_NUMBER`, `B-SWIFT_CODE`, `I-SWIFT_CODE`, `L-SWIFT_CODE`, `U-SWIFT_CODE`, `B-MAC_ADDRESS`, `I-MAC_ADDRESS`, `L-MAC_ADDRESS`, `U-MAC_ADDRESS`, `B-AGE`, `I-AGE`, `L-AGE`, `U-AGE`]
    </details>
-  This dataset is collected from [Hugging Face Datasets](https://huggingface.co/datasets/beki/privy).
  > A synthetic PII dataset generated using [Privy](https://github.com/pixie-io/pixie/tree/main/src/datagen/pii/privy), a tool which parses OpenAPI specifications and generates synthetic request payloads, searching for keywords in API schema definitions to select appropriate data providers. Generated API payloads are converted to various protocol trace formats like JSON and SQL to approximate the data developers might encounter while debugging applications.
-  Transformations:
   1. The NER tags are encoded with an `UNIFIED ENCODING SCHEMA`.
   2. Each datapoint(`sentence` or `document`) is saved as a json file with keys - `text`(string) and `ner_tags`(array).
-  Augmentation with additional data sources is required to include additional PII tags.
-  Tradeoffs/Assumptions:
   1. The data is pre-tokenized.
   2. The datapoints are independent sentences with no information of document ids.
   3. The tags are in BILOU notation. They are converted into IOB2 notation by mapping `U`->`B` & `L`->`I`
- Licensing Information: MIT license
- [Datacard](https://huggingface.co/datasets/beki/privy#dataset-card-for-privy-english), [GitHub Repo](https://github.com/pixie-io/pixie/tree/main/src/datagen/pii/privy)

## 11. TweetNER7

-  This data is appropriate for PII Detection as it includes few PII tags.
    -  NER tags list:[`B-corporation`, `B-creative_work`, `B-event`, `B-group`, `B-location`, `B-person`, `B-product`, `I-corporation`, `I-creative_work`, `I-event`, `I-group`, `I-location`, `I-person`, `I-product`, `O`]
-  This dataset is collected from [Hugging Face Datasets](https://huggingface.co/datasets/tner/tweetner7).
  > A NER dataset which contains seven entity types annotated over 11,382 tweets from September 2019 to August 2021.
-  Transformations:
   1. The NER tags are encoded with an `UNIFIED ENCODING SCHEMA`.
   2. Each datapoint(`sentence` or `document`) is saved as a json file with keys - `text`(string) and `ner_tags`(array).
-  Augmentation with additional data sources is required to include additional PII tags.
-  Tradeoffs/Assumptions:
   1. The data is pre-tokenized.
   2. The datapoints are independent sentences with no information of document ids.
- Licensing Information: MIT license 
- [Datacard](https://huggingface.co/datasets/tner/tweetner7#dataset-card-for-tnertweetner7), [Official Paper](https://arxiv.org/abs/2210.03797), [Official GitHub Repo](https://github.com/asahi417/tner/tree/master/examples/tweetner7_paper)


## 12.ubb-endava-conll-assistant-ner

-  This data is appropriate for PII Detection as it includes few PII tags.
    -  NER tags list:[`O`, `B-PER`, `I-PER`, `B-ORG`, `I-ORG`, `B-LOC`, `I-LOC`, `B-MISC`, `I-MISC`]
-  This dataset is collected from [Hugging Face Datasets](https://huggingface.co/datasets/BeardedJohn/ubb-endava-conll-assistant-ner).
  > **No Dataset description/card.**
-  Transformations:
   1. The NER tags are encoded with an `UNIFIED ENCODING SCHEMA`.
   2. Each datapoint(`sentence` or `document`) is saved as a json file with keys - `text`(string) and `ner_tags`(array).
-  Augmentation with additional data sources is required to include additional PII tags.
-  Tradeoffs/Assumptions:
   1. The data is pre-tokenized.
   2. The datapoints are independent sentences with no information of document ids.
- Licensing Information: `NA`

## 13. WikiAnn

-  This data is appropriate for PII Detection as it includes few PII tags.
    -  NER tags list:[`B-LOC`, `B-ORG`, `B-PER`, `I-LOC`, `I-ORG`, `I-PER`, `O`]
-  This dataset is collected from [Hugging Face Datasets](https://huggingface.co/datasets/tner/wikiann).
  > A NER dataset formatted in a part of [TNER](https://github.com/asahi417/tner) project.
-  Transformations:
   1. The NER tags are encoded with an `UNIFIED ENCODING SCHEMA`.
   2. Each datapoint(`sentence` or `document`) is saved as a json file with keys - `text`(string) and `ner_tags`(array).
-  Augmentation with additional data sources is required to include additional PII tags.
-  Tradeoffs/Assumptions:
   1. The data is pre-tokenized.
   2. The datapoints are independent sentences with no information of document ids.
- Licensing Information: MIT license 
- [Datacard](https://huggingface.co/datasets/tner/wikiann#dataset-summary), [Official Paper](https://aclanthology.org/P17-1178/)

## 14. WikiNEuRal

-  This data is appropriate for PII Detection as it includes few PII tags.
    -  NER tags list:[`O`, `B-PER`, `I-PER`, `B-ORG`, `I-ORG`, `B-LOC`, `I-LOC`, `B-MISC`, `I-MISC`]
-  This dataset is collected from [Hugging Face Datasets](https://huggingface.co/datasets/Babelscape/wikineural).
  > WikiNEuRal consists in a novel technique which builds upon a multilingual lexical knowledge base (i.e., BabelNet) and transformer-based architectures (i.e., BERT) to produce high-quality annotations for multilingual NER.
-  Transformations:
   1. Only English data is used.
   2. The NER tags are encoded with an `UNIFIED ENCODING SCHEMA`.
   3. Each datapoint(`sentence` or `document`) is saved as a json file with keys - `text`(string) and `ner_tags`(array).
-  Augmentation with additional data sources is required to include additional PII tags.
-  Tradeoffs/Assumptions:
   1. The data is pre-tokenized.
   2. The datapoints are independent sentences with no information of document ids.
- Licensing Information: CC BY-SA-NC 4.0
Public License
- [Datacard](https://huggingface.co/datasets/Babelscape/wikineural#dataset-card-for-wikineural-dataset), [Official Paper](https://aclanthology.org/2021.findings-emnlp.215/)

## 15. WNUT17

-  This data is appropriate for PII Detection as it includes few PII tags.
    -  NER tags list:[`O`, `B-corporation`, `I-corporation`, `B-creative-work`, `I-creative-work`, `B-group`, `I-group`, `B-location`, `I-location`, `B-person`, `I-person`, `B-product`, `I-product`]
-  This dataset is collected from [Hugging Face Datasets](https://huggingface.co/datasets/wnut_17).
  > This dataset for the [WNUT 17 Emerging Entities task](https://noisy-text.github.io/2017/emerging-rare-entities.html), with supplemental information. Text comes from a few sources. They are: YouTube comments, Stack Overflow responses, Twitter text around four separate major events in 2016/17, unfiltered Twitter text from 2010, and Reddit comments.
-  Transformations:
   1. The NER tags are encoded with an `UNIFIED ENCODING SCHEMA`.
   2. Each datapoint(`sentence` or `document`) is saved as a json file with keys - `text`(string) and `ner_tags`(array).
-  Augmentation with additional data sources is required to include additional PII tags.
-  Tradeoffs/Assumptions:
   1. The data is pre-tokenized.
   2. The datapoints are independent sentences with no information of document ids.
- Licensing Information: Creative Commons Attribution 4.0 International (CC BY 4.0)
- [Datacard](https://huggingface.co/datasets/wnut_17#dataset-card-for-wnut_17), [Official Site](http://noisy-text.github.io/2017/emerging-rare-entities.html), [Official Paper](https://aclanthology.org/W17-4418.pdf)

## 16. Reviews with drift

-  This data is appropriate for PII Detection as it includes few PII tags.
    -  NER tags list:[`O`, `B-PER`, `I-PER`, `B-ORG`, `I-ORG`, `B-LOC`, `I-LOC`]
-  This dataset is collected from [Hugging Face Datasets](https://huggingface.co/datasets/arize-ai/xtreme_en).
  > This dataset consists of a large Movie Review Dataset mixed with some reviews from a Hotel Review Dataset. The training/validation set are purely obtained from the Movie Review Dataset while the production set is mixed.
-  Transformations:
   1. The NER tags are encoded with an `UNIFIED ENCODING SCHEMA`.
   2. Each datapoint(`sentence` or `document`) is saved as a json file with keys - `text`(string) and `ner_tags`(array).
-  Augmentation with additional data sources is required to include additional PII tags.
-  Tradeoffs/Assumptions:
   1. The data is pre-tokenized.
   2. The datapoints are independent sentences with no information of document ids.
- Licensing Information: MIT license 
- [Datacard](https://huggingface.co/datasets/arize-ai/xtreme_en#dataset-card-for-reviews_with_drift)