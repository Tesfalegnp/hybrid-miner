"""Candidate-record construction from exact, source-linked PeTTa bindings."""

import hashlib
import json
from copy import deepcopy

import pytest

from hybrid_miner.contracts import PatternRecord
from hybrid_miner.contracts.semantic_document import SemanticDocument
from hybrid_miner.emission.emit_petta import emit_petta
from hybrid_miner.emission.symbols import entity_symbol, fact_head
from hybrid_miner.mining.build_pattern_records import (
    _canonical_term,
    _pattern_id,
    _record,
)
from hybrid_miner.mining.exact_matches import (
    _documents,
    _evidence_index,
    _facts,
    _linked_binding,
    _pattern_clauses,
)
from hybrid_miner.ontology import OntologyBundle


def test_negative_pattern_canonical_term_differs_from_positive() -> None:
    bundle = OntologyBundle.model_validate(
        {
            "contract_version": "ontology-bundle-v1",
            "bundle_id": "record-test",
            "bundle_version": "1",
            "ontology_versions": ["upper-v1"],
            "types": ["Event"],
            "predicates": [
                {
                    "name": "Event",
                    "ontology_version": "upper-v1",
                    "argument_types": [["Event"]],
                }
            ],
        }
    )
    positive = _canonical_term((("Event@upper-v1", "$v0"),), bundle)
    negative = _canonical_term(
        ((fact_head("Event", "upper-v1", "negative"), "$v0"),), bundle
    )

    assert positive == "(Event $v0)"
    assert negative == "(Negated-Event $v0)"
    assert negative != positive
    prohibited = _canonical_term(
        ((fact_head("Event", "upper-v1", "negative", "permission"), "$v0"),), bundle
    )
    # "may not": the parser's (Not (Permission p)), a prohibition
    assert prohibited == "(Negated-Permission-Event $v0)"
    # "must not": the parser's (Obligation (Not p))
    must_not = _canonical_term(
        ((fact_head("Event", "upper-v1", "negative", "obligation"), "$v0"),), bundle
    )
    assert must_not == "(Obligation-Negated-Event $v0)"


@pytest.mark.parametrize("duplicates", [(), (0,), (1,), (0, 1, 1)])
def test_builds_typed_candidate_and_rejects_changed_evidence(
    tmp_path, duplicates
) -> None:
    bundle = OntologyBundle.model_validate(
        {
            "contract_version": "ontology-bundle-v1",
            "bundle_id": "record-test",
            "bundle_version": "1",
            "ontology_versions": ["upper-v1"],
            "types": ["Event", "Entity"],
            "predicates": [
                {
                    "name": "Event",
                    "ontology_version": "upper-v1",
                    "argument_types": [["Event"]],
                },
                {
                    "name": "Agent",
                    "ontology_version": "upper-v1",
                    "argument_types": [["Event"], ["Entity"]],
                },
            ],
        }
    )
    document = SemanticDocument.model_validate(
        {
            "document_id": "doc-1",
            "corpus_id": "corpus-1",
            "source_text": "Nora sang.",
            "parser": {
                "model": "teacher",
                "parser_version": "parser-v1",
                "prompt_version": "prompt-v1",
                "ontology_versions": ["upper-v1"],
            },
            "entities": [
                {"id": "nora", "type": "Entity", "span": {"start": 0, "end": 4}},
                {"id": "singing", "type": "Event", "span": {"start": 5, "end": 9}},
            ],
            "assertions": [
                {
                    "predicate": "Event",
                    "arguments": ["singing"],
                    "argument_types": ["Event"],
                    "status": "extracted-hypothesis",
                    "factuality": "asserted",
                    "confidence": 0.95,
                    "source_spans": [{"start": 5, "end": 9}],
                },
                {
                    "predicate": "Agent",
                    "arguments": ["singing", "nora"],
                    "argument_types": ["Event", "Entity"],
                    "status": "extracted-hypothesis",
                    "factuality": "asserted",
                    "confidence": 0.9,
                    "source_spans": [{"start": 0, "end": 9}],
                },
            ],
        }
    )
    payload = document.model_dump(mode="json")
    payload["assertions"].extend(
        document.assertions[index].model_dump(mode="json") for index in duplicates
    )
    document = SemanticDocument.model_validate(payload)
    source = tmp_path / "documents.jsonl"
    source.write_text(document.canonical_json() + "\n", encoding="utf-8")
    atoms = tmp_path / "facts.metta"
    provenance = tmp_path / "provenance.jsonl"
    emit_petta(
        bundle=bundle,
        input_path=source,
        atoms_path=atoms,
        metadata_path=tmp_path / "metadata.metta",
        provenance_path=provenance,
    )
    facts = _facts(atoms)
    documents = _documents(source, bundle)
    evidence = _evidence_index(provenance, facts, documents, bundle)
    pattern = "(, (Agent@upper-v1 $v0 $v1) (Event@upper-v1 $v0))"
    clauses, variables = _pattern_clauses(pattern, bundle)
    binding = _linked_binding(
        clauses,
        variables,
        (
            entity_symbol("corpus-1", "doc-1", "singing"),
            entity_symbol("corpus-1", "doc-1", "nora"),
        ),
        facts=facts,
        evidence=evidence,
        documents=documents,
    )
    digest = hashlib.sha256(atoms.read_bytes()).hexdigest()
    row = {
        "pattern": pattern,
        "exact_bindings": [binding],
        "reported_support": 1,
        "bundle_id": "record-test",
        "bundle_version": "1",
        "graph_sha256": digest,
        "miner_revision": "miner-revision-1",
        "petta_revision": "petta-revision-1",
    }
    record = _record(
        row,
        bundle=bundle,
        facts=facts,
        documents=documents,
        evidence=evidence,
        graph_sha256=digest,
    )
    assert record.contract_version == "pattern-record-v1"
    assert record.canonical_term == "(, (Agent $v0 $v1) (Event $v0))"
    assert record.ontology_groundings == ("upper-v1:Agent", "upper-v1:Event")
    assert record.type_constraints == {"$v0": "Event", "$v1": "Entity"}
    assert record.cheap_features == {"clause_count": 2, "variable_count": 2}
    assert record.expensive_endpoint == {"observed_support": 1}
    assert len(binding["facts"]) == 2
    assert len(binding["evidence"]) == 2 + len(duplicates)
    assert len(record.parser_confidences) == 2 + len(duplicates)
    expected_id = hashlib.sha256(
        json.dumps(
            ["pattern-id-v1", bundle.bundle_id, bundle.bundle_version, pattern],
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    assert record.id == f"pattern-{expected_id}"
    assert record.expensive_trace is not None
    assert record.expensive_trace["factuality_counts"] == {
        "asserted": 2 + len(duplicates)
    }
    assert record.status == "candidate"

    filtered = dict(
        row,
        reported_support=3,
        qualifying_support=1,
        excluded_bindings=[{}, {}],
        minimum_support=1,
        support_policy="distinct-ground-facts-v1",
    )
    filtered_record = _record(
        filtered,
        bundle=bundle,
        facts=facts,
        documents=documents,
        evidence=evidence,
        graph_sha256=digest,
    )
    assert filtered_record.expensive_endpoint == {"observed_support": 1}
    assert filtered_record.expensive_trace["reported_support"] == 3
    assert filtered_record.expensive_trace["excluded_binding_count"] == 2
    filtered["qualifying_support"] = 2
    with pytest.raises(ValueError, match="support differs from binding count"):
        _record(
            filtered,
            bundle=bundle,
            facts=facts,
            documents=documents,
            evidence=evidence,
            graph_sha256=digest,
        )

    row["exact_bindings"][0]["evidence"][0]["source_spans"][0]["text"] = "wrong"
    with pytest.raises(ValueError, match="disagrees with source evidence"):
        _record(
            row,
            bundle=bundle,
            facts=facts,
            documents=documents,
            evidence=evidence,
            graph_sha256=digest,
        )


def test_pattern_id_preserves_field_boundaries_and_qualified_meaning() -> None:
    def bundle(identifier, version):
        return OntologyBundle.model_validate(
            {
                "contract_version": "ontology-bundle-v1",
                "bundle_id": identifier,
                "bundle_version": version,
                "ontology_versions": ["test-v1"],
                "types": ["Node"],
            }
        )

    pattern = "(Node@test-v1 $v0)"
    first, second = bundle("foo", "bar:baz"), bundle("foo:bar", "baz")
    assert _pattern_id(first, pattern) != _pattern_id(second, pattern)
    assert _pattern_id(first, pattern) == _pattern_id(first, pattern)
    assert _pattern_id(first, pattern) != _pattern_id(first, "(Node@test-v2 $v0)")
    unicode_bundle = bundle("réseau", "版:1")
    assert _pattern_id(unicode_bundle, pattern) == _pattern_id(
        bundle("réseau", "版:1"), pattern
    )


def test_binding_order_preserves_occurrences_and_identical_record_bytes(tmp_path):
    bundle = OntologyBundle.model_validate(
        {
            "contract_version": "ontology-bundle-v1",
            "bundle_id": "ordering",
            "bundle_version": "1",
            "ontology_versions": ["test-v1"],
            "types": ["Node"],
            "predicates": [
                {
                    "name": "Tagged",
                    "ontology_version": "test-v1",
                    "argument_types": [["Node"]],
                }
            ],
        }
    )
    source_documents = []
    for name, confidences in (("z", (0.8, 0.4)), ("a", (0.9, 0.6))):
        source_documents.append(
            SemanticDocument.model_validate(
                {
                    "document_id": name,
                    "corpus_id": "ordering",
                    "source_text": "N.",
                    "parser": {
                        "model": "example",
                        "parser_version": "1",
                        "prompt_version": "1",
                        "ontology_versions": ["test-v1"],
                    },
                    "entities": [
                        {"id": "n", "type": "Node", "span": {"start": 0, "end": 1}}
                    ],
                    "assertions": [
                        {
                            "predicate": "Tagged",
                            "arguments": ["n"],
                            "argument_types": ["Node"],
                            "status": "extracted-hypothesis",
                            "confidence": confidence,
                            "source_spans": [{"start": 0, "end": index + 1}],
                        }
                        for index, confidence in enumerate(confidences)
                    ],
                }
            )
        )
    source = tmp_path / "documents.jsonl"
    source.write_text(
        "".join(doc.canonical_json() + "\n" for doc in source_documents),
        encoding="utf-8",
    )
    atoms, provenance = tmp_path / "facts.metta", tmp_path / "provenance.jsonl"
    emit_petta(
        bundle=bundle,
        input_path=source,
        atoms_path=atoms,
        metadata_path=tmp_path / "metadata.metta",
        provenance_path=provenance,
    )
    facts, documents = _facts(atoms), _documents(source, bundle)
    evidence = _evidence_index(provenance, facts, documents, bundle)
    pattern = "(Tagged@test-v1 $v0)"
    clauses, variables = _pattern_clauses(pattern, bundle)
    bindings = [
        _linked_binding(
            clauses,
            variables,
            (entity_symbol("ordering", doc.document_id, "n"),),
            facts=facts,
            evidence=evidence,
            documents=documents,
        )
        for doc in source_documents
    ]
    digest = hashlib.sha256(atoms.read_bytes()).hexdigest()
    row = {
        "pattern": pattern,
        "exact_bindings": bindings,
        "reported_support": 2,
        "bundle_id": bundle.bundle_id,
        "bundle_version": bundle.bundle_version,
        "graph_sha256": digest,
        "miner_revision": "miner",
        "petta_revision": "petta",
    }
    options = dict(
        bundle=bundle,
        facts=facts,
        documents=documents,
        evidence=evidence,
        graph_sha256=digest,
    )
    first = _record(row, **options)
    reordered = deepcopy(row)
    reordered["exact_bindings"].reverse()
    second = _record(reordered, **options)
    assert first.to_canonical_json() == second.to_canonical_json()
    assert first.parser_confidences == (0.9, 0.6, 0.8, 0.4)
    assert first.expensive_endpoint == {"observed_support": 2}

    repeated = deepcopy(row)
    repeated["exact_bindings"].append(deepcopy(bindings[0]))
    repeated["reported_support"] = 3
    with pytest.raises(ValueError, match="repeats a binding"):
        _record(repeated, **options)
    reordered["exact_bindings"][0]["evidence"][0]["confidence"] = 0.1
    with pytest.raises(ValueError, match="disagrees with source evidence"):
        _record(reordered, **options)


@pytest.mark.parametrize(
    ("polarity", "modality", "head"),
    [
        ("negative", "obligation", "Obligation-Negated-Event"),  # must not sing
        ("negative", "permission", "Negated-Permission-Event"),  # may not sing
        ("positive", "permission", "Permission-Event"),  # may sing
    ],
)
def test_modal_record_keeps_its_head_and_counts(
    tmp_path, polarity, modality, head
) -> None:
    bundle = OntologyBundle.model_validate(
        {
            "contract_version": "ontology-bundle-v1",
            "bundle_id": "record-test",
            "bundle_version": "1",
            "ontology_versions": ["upper-v1"],
            "types": ["Event", "Entity"],
            "predicates": [
                {
                    "name": "Event",
                    "ontology_version": "upper-v1",
                    "argument_types": [["Event"]],
                },
                {
                    "name": "Agent",
                    "ontology_version": "upper-v1",
                    "argument_types": [["Event"], ["Entity"]],
                },
            ],
        }
    )
    payload = {
        "document_id": "doc-1",
        "corpus_id": "corpus-1",
        "source_text": "Nora sang.",
        "parser": {
            "model": "teacher",
            "parser_version": "parser-v1",
            "prompt_version": "prompt-v1",
            "ontology_versions": ["upper-v1"],
        },
        "entities": [
            {"id": "nora", "type": "Entity", "span": {"start": 0, "end": 4}},
            {"id": "singing", "type": "Event", "span": {"start": 5, "end": 9}},
        ],
        "assertions": [
            {
                "predicate": "Event",
                "arguments": ["singing"],
                "argument_types": ["Event"],
                "status": "extracted-hypothesis",
                "factuality": "asserted",
                "polarity": polarity,
                "modality": modality,
                "confidence": 0.95,
                "source_spans": [{"start": 5, "end": 9}],
            },
            {
                "predicate": "Agent",
                "arguments": ["singing", "nora"],
                "argument_types": ["Event", "Entity"],
                "status": "extracted-hypothesis",
                "factuality": "asserted",
                "confidence": 0.9,
                "source_spans": [{"start": 0, "end": 9}],
            },
        ],
    }
    source = tmp_path / "documents.jsonl"
    source.write_text(
        SemanticDocument.model_validate(payload).canonical_json() + "\n",
        encoding="utf-8",
    )
    atoms = tmp_path / "facts.metta"
    provenance = tmp_path / "provenance.jsonl"
    emit_petta(
        bundle=bundle,
        input_path=source,
        atoms_path=atoms,
        metadata_path=tmp_path / "metadata.metta",
        provenance_path=provenance,
    )
    facts = _facts(atoms)
    documents = _documents(source, bundle)
    evidence = _evidence_index(provenance, facts, documents, bundle)
    pattern = f"(, (Agent@upper-v1 $v0 $v1) ({head}@upper-v1 $v0))"
    clauses, variables = _pattern_clauses(pattern, bundle)
    binding = _linked_binding(
        clauses,
        variables,
        (
            entity_symbol("corpus-1", "doc-1", "singing"),
            entity_symbol("corpus-1", "doc-1", "nora"),
        ),
        facts=facts,
        evidence=evidence,
        documents=documents,
    )
    linked = [row for row in binding["evidence"] if row["predicate"] == "Event"]
    assert [(row["polarity"], row["modality"]) for row in linked] == [
        (polarity, modality)
    ]
    digest = hashlib.sha256(atoms.read_bytes()).hexdigest()
    row = {
        "pattern": pattern,
        "exact_bindings": [binding],
        "reported_support": 1,
        "bundle_id": "record-test",
        "bundle_version": "1",
        "graph_sha256": digest,
        "miner_revision": "miner-revision-1",
        "petta_revision": "petta-revision-1",
    }
    record = _record(
        row,
        bundle=bundle,
        facts=facts,
        documents=documents,
        evidence=evidence,
        graph_sha256=digest,
    )
    assert record.canonical_term == f"(, (Agent $v0 $v1) ({head} $v0))"
    assert record.expensive_trace["polarity_counts"] == {
        "positive": 1 + (polarity == "positive"),
        **({"negative": 1} if polarity == "negative" else {}),
    }
    assert record.expensive_trace["modality_counts"] == {"none": 1, modality: 1}

    # the same evidence under another modality must be refused, not merged
    changed = deepcopy(payload)
    changed["assertions"][0]["modality"] = (
        "obligation" if modality == "permission" else "permission"
    )
    other = tmp_path / "changed.jsonl"
    other.write_text(
        SemanticDocument.model_validate(changed).canonical_json() + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="predicate differs from pattern"):
        _record(
            row,
            bundle=bundle,
            facts=facts,
            documents=_documents(other, bundle),
            evidence=evidence,
            graph_sha256=digest,
        )


def test_preserves_discovery_metadata_and_actual_depth_without_clause_inference(
    tmp_path,
) -> None:
    bundle = OntologyBundle.model_validate(
        {
            "contract_version": "ontology-bundle-v1",
            "bundle_id": "meta-test",
            "bundle_version": "1",
            "ontology_versions": ["upper-v1"],
            "types": ["Event", "Entity"],
            "predicates": [
                {
                    "name": "Event",
                    "ontology_version": "upper-v1",
                    "argument_types": [["Event"]],
                },
                {
                    "name": "Agent",
                    "ontology_version": "upper-v1",
                    "argument_types": [["Event"], ["Entity"]],
                },
            ],
        }
    )
    document = SemanticDocument.model_validate(
        {
            "document_id": "doc-1",
            "corpus_id": "corpus-1",
            "source_text": "Nora sang.",
            "parser": {
                "model": "teacher",
                "parser_version": "parser-v1",
                "prompt_version": "prompt-v1",
                "ontology_versions": ["upper-v1"],
            },
            "entities": [
                {"id": "nora", "type": "Entity", "span": {"start": 0, "end": 4}},
                {"id": "singing", "type": "Event", "span": {"start": 5, "end": 9}},
            ],
            "assertions": [
                {
                    "predicate": "Event",
                    "arguments": ["singing"],
                    "argument_types": ["Event"],
                    "status": "extracted-hypothesis",
                    "confidence": 0.95,
                    "source_spans": [{"start": 5, "end": 9}],
                },
                {
                    "predicate": "Agent",
                    "arguments": ["singing", "nora"],
                    "argument_types": ["Event", "Entity"],
                    "status": "extracted-hypothesis",
                    "confidence": 0.9,
                    "source_spans": [{"start": 0, "end": 9}],
                },
            ],
        }
    )
    source = tmp_path / "documents.jsonl"
    source.write_text(document.canonical_json() + "\n", encoding="utf-8")
    atoms = tmp_path / "facts.metta"
    provenance = tmp_path / "provenance.jsonl"
    emit_petta(
        bundle=bundle,
        input_path=source,
        atoms_path=atoms,
        metadata_path=tmp_path / "metadata.metta",
        provenance_path=provenance,
    )
    facts = _facts(atoms)
    documents = _documents(source, bundle)
    evidence = _evidence_index(provenance, facts, documents, bundle)
    pattern = "(, (Agent@upper-v1 $v0 $v1) (Event@upper-v1 $v0))"
    clauses, variables = _pattern_clauses(pattern, bundle)
    binding = _linked_binding(
        clauses,
        variables,
        (
            entity_symbol("corpus-1", "doc-1", "singing"),
            entity_symbol("corpus-1", "doc-1", "nora"),
        ),
        facts=facts,
        evidence=evidence,
        documents=documents,
    )
    digest = hashlib.sha256(atoms.read_bytes()).hexdigest()
    row = {
        "pattern": pattern,
        "exact_bindings": [binding],
        "reported_support": 1,
        "qualifying_support": 1,
        "distinct_document_support": 1,
        "excluded_bindings": [],
        "minimum_support": 1,
        "support_policy": "distinct-ground-facts-v1",
        "bundle_id": "meta-test",
        "bundle_version": "1",
        "graph_sha256": digest,
        "miner_revision": "miner-rev",
        "petta_revision": "petta-rev",
        "discovery_depth": 0,
        "generator_strategy": "direct_proposal",
        "generator_history": ["direct_proposal:p-1"],
        "discovery_mode": "rare",
        "exploration_reason": "task_relevance:Agent",
        "config_digest": "cfg-abc",
        "discovery_config": {"min_support": 2, "strategies": ["direct_proposal"]},
    }
    record = _record(
        row,
        bundle=bundle,
        facts=facts,
        documents=documents,
        evidence=evidence,
        graph_sha256=digest,
    )
    assert record.generator_history == ("direct_proposal:p-1",)
    assert record.discovery_metadata is not None
    assert record.discovery_metadata["discovery_depth"] == 0
    assert record.discovery_metadata["generator_strategy"] == "direct_proposal"
    assert record.discovery_metadata["discovery_mode"] == "rare"
    assert record.discovery_metadata["exploration_reason"] == "task_relevance:Agent"
    assert record.discovery_metadata["distinct_document_support"] == 1
    assert record.discovery_metadata["config_digest"] == "cfg-abc"
    assert record.discovery_metadata["evidence_validation_status"] == "verified"
    assert PatternRecord.from_canonical_json(record.to_canonical_json()) == record
