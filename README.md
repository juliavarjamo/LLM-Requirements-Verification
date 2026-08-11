# LLM-Requirements-Verification
## Requirement Verification by Inspection Dataset and Results

## Purpose
This dataset was created to evaluate Large Language Models (LLMs) in requirements verification by inspection. The evaluation focuses on identifying and analysing hallucinations and other error patterns in LLM-generated compliance assessments. 

## Disclaimer
The requirements in this dataset are research-created requirements formulated based on interpretations of publicly available NASA technical documentation. Hence, they are not official requirements and have not been issued, approved, endorsed, or validated. 

The ground truth labels, rationales, reasoning categories, and difficulty assessments are also research annotations created for this study. NASA is the source of the referenced technical documentation only and is not affiliated with this dataset or its evaluation results.

## The Dataset
The dataset is based on publicly available NASA technical documentation retrieved from the [NASA Technical Reports Server (NTRS)](https://ntrs.nasa.gov).

The dataset contains 160 requirement-evidence pairs based on 16 NASA technical source documents. These documents provide the evidence used to formulate the research requirements and assess their compliance. Each dataset entry contains:
- A research created requirement
- An evidence excerpt from the source documentation
- A ground truth compliance label
- A ground truth rationale
- A target reasoning category and difficulty level
- Source, location, document type, domain, subdomain, requirement type and other supporting metadata

The ground truth compliance labels are:
- FC - Fully Compliant
- PC - Partially Compliant
- NC - Non-Compliant
- II - Insufficient Information

The dataset uses the following reasoning categories:
- Explicit Reasoning
- Implicit Reasoning 
- Numerical Reasoning
- Missing Information
- Contradictory Evidence
- Multi-Step Reasoning 

## Evaluation
The dataset is used to compare the compliance decisions and justifications produced by different LLMs with the ground truth assessments. The results support analysis of:
- Compliance classification accuracy
- Hallucinated claims or evidence
- Unsupported conclusions
- Reasoning errors
- Differences between models and reasoning categories

## Data Sources
All referenced source documents are publicly accessible through NASA NTRS. The dataset does not reproduce complete NASA publications. It identifies the original documents and relevant evidence locations and includes only the excerpts needed for the evaluation.
