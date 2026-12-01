from logicguard.core.diff_slicer import slice_diff
from logicguard.core.models import Finding, RuleContext, ScanResult, Severity
from logicguard.rules.base import BaseRule, RuleRegistry


class _RouteGuardTestRule(BaseRule):
    rule_id = "test-route-guard"
    title = "Route missing authorization check"
    default_severity = Severity.HIGH
    cwe_id = "CWE-862"
    languages = ("python",)

    def ast_match(self, context: RuleContext) -> bool:
        return self.supports_language(context.language) and bool(context.ast_signals.get("routes"))

    def build_prompt(self, context: RuleContext) -> str:
        return (
            f"Rule {self.rule_id} on {context.file_path}:"
            f"{context.ast_signals['start_line']}-{context.ast_signals['end_line']} "
            f"({context.function_name})\n{context.diff_hunk}"
        )


def test_diff_to_rule_candidates_end_to_end() -> None:
    source = (
        "def format_name(name: str) -> str:\n"
        "    return name.strip()\n\n"
        '@app.post("/admin/wipe")\n'
        "def wipe_all(db):\n"
        "    return db.truncate()\n"
    )
    diff = (
        "diff --git a/routes.py b/routes.py\n"
        "--- a/routes.py\n"
        "+++ b/routes.py\n"
        "@@ -4,3 +4,3 @@\n"
        ' @app.post("/admin/wipe")\n'
        " def wipe_all(db):\n"
        "+    return db.truncate()\n"
    )
    contexts = slice_diff(diff, file_sources={"routes.py": source})
    assert len(contexts) == 1
    ctx = contexts[0]
    registry = RuleRegistry()
    registry.register(_RouteGuardTestRule())
    matched = registry.match_candidates(ctx)
    assert [r.rule_id for r in matched] == ["test-route-guard"]
    prompt = matched[0].build_prompt(ctx)
    assert "wipe_all" in prompt and "routes.py:4-6" in prompt
    result = ScanResult(
        findings=[
            Finding(
                rule_id=matched[0].rule_id,
                title=matched[0].title,
                severity=matched[0].default_severity,
                confidence=0.95,
                file_path=ctx.file_path,
                start_line=int(ctx.ast_signals["start_line"]),
                end_line=int(ctx.ast_signals["end_line"]),
                explanation="Unprotected destructive admin endpoint.",
                remediation="Require admin authorization.",
                cwe_id=matched[0].cwe_id,
            )
        ],
        files_scanned=1,
        candidates_evaluated=1,
        provider="mock-core-test",
        duration_ms=1.2,
    )
    assert len(result.findings) == 1
