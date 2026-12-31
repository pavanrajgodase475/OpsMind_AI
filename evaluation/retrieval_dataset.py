"""
OpsMind AI retrieval evaluation dataset.

Canonical source:
Document ID: 1
Filename: sample_operations.pdf

Document ID 2 is an exact duplicate and is excluded.

The relevance labels are based on the actual contents
of the five canonical document chunks.
"""

EVALUATION_DATASET = [
    {
        "id": "Q001",
        "query": "How many software subscriptions are unused?",
        "relevant_chunk_ids": {6},
        "relevance": {6: 3},
        "topic": "software_subscriptions",
    },
    {
        "id": "Q002",
        "query": "What is causing unnecessary electricity expenses?",
        "relevant_chunk_ids": {5},
        "relevance": {5: 3},
        "topic": "electricity_expenses",
    },
    {
        "id": "Q003",
        "query": "How much did the company spend on office supplies?",
        "relevant_chunk_ids": {4},
        "relevance": {4: 3},
        "topic": "office_expenses",
    },
    {
        "id": "Q004",
        "query": "What operational recommendations can reduce company costs?",
        "relevant_chunk_ids": {7},
        "relevance": {7: 3},
        "topic": "operational_recommendations",
    },
    {
        "id": "Q005",
        "query": "By what percentage did office supply spending rise?",
        "relevant_chunk_ids": {4},
        "relevance": {4: 3},
        "topic": "paraphrased_office_expenses",
    },
    {
        "id": "Q006",
        "query": "How many software subscriptions were actually used during the previous three months?",
        "relevant_chunk_ids": {6},
        "relevance": {6: 3},
        "topic": "numerical_reasoning",
    },
    {
        "id": "Q007",
        "query": "What was the combined office supplies and electricity expenditure in December?",
        "relevant_chunk_ids": {4, 5},
        "relevance": {4: 3, 5: 3},
        "topic": "multi_section_expense",
    },
    {
        "id": "Q008",
        "query": "How can management address electricity being consumed when employees are not working?",
        "relevant_chunk_ids": {5, 7},
        "relevance": {5: 3, 7: 3},
        "topic": "problem_and_recommendation",
    },
    {
        "id": "Q009",
        "query": "What should the company do about software licenses that employees have not used?",
        "relevant_chunk_ids": {6, 7},
        "relevance": {6: 3, 7: 3},
        "topic": "problem_and_recommendation",
    },
    {
        "id": "Q010",
        "query": "Which areas of the business are contributing to the expenses discussed in the report?",
        "relevant_chunk_ids": {4, 5, 6},
        "relevance": {4: 3, 5: 3, 6: 3},
        "topic": "multi_section_retrieval",
    },
    {
        "id": "Q011",
        "query": "What should the operations department improve to make better use of company resources?",
        "relevant_chunk_ids": {8},
        "relevance": {8: 3},
        "topic": "resource_utilization",
    },
    {
        "id": "Q012",
        "query": "How did December office supply costs compare with the previous month?",
        "relevant_chunk_ids": {4},
        "relevance": {4: 3},
        "topic": "historical_comparison",
    },
    {
        "id": "Q013",
        "query": "What organizational changes could help address excessive power consumption and improve efficiency?",
        "relevant_chunk_ids": {5, 8},
        "relevance": {5: 3, 8: 3},
        "topic": "cross_section_reasoning",
    },
    {
        "id": "Q014",
        "query": "Which resources are underutilized and what actions should management take to improve their utilization?",
        "relevant_chunk_ids": {6, 7, 8},
        "relevance": {6: 3, 7: 3, 8: 3},
        "topic": "multi_section_reasoning",
    },
]
