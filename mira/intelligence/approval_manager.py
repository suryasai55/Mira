"""Action-bound approval manager reusing UFO2's confirmation prompt UX."""

from __future__ import annotations

from typing import Callable, Optional

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Confirm
from rich import box

from mira.core.schemas import (
    ActionRequest,
    AuthorizationToken,
    RiskAssessment,
    RiskLevel,
)
from mira.intelligence.risk_engine import RiskEngine
from mira.safety.policy import redact_sensitive_data

console = Console()


ApprovalCallback = Callable[[ActionRequest, RiskAssessment], bool]


def default_console_approval(request: ActionRequest, assessment: RiskAssessment) -> bool:
    """Display risk level, reasons, redacted action/target, and request explicit approval."""
    safe_args = redact_sensitive_data(request.arguments)
    color = "red" if assessment.risk_level in (RiskLevel.HIGH, RiskLevel.CRITICAL) else "yellow"
    reasons_text = "\n".join(f"• {r}" for r in assessment.reasons) or "• Policy requires confirmation."
    panel = Panel(
        f"[bold {color}]Risk Level:[/bold {color}] {assessment.risk_level.value}\n"
        f"[bold white]Action:[/bold white] [cyan]{request.tool_name}({safe_args})[/cyan]\n"
        f"[bold white]Target:[/bold white] [cyan]{assessment.target_summary}[/cyan]\n"
        f"[bold white]Action Digest:[/bold white] [dim]{assessment.action_digest[:16]}...[/dim]\n\n"
        f"[bold white]Why approval is required:[/bold white]\n{reasons_text}",
        title=f"MIRA Risk Approval ({assessment.risk_level.value})",
        border_style=color,
        box=box.HEAVY,
    )
    console.print()
    console.print(panel)
    return Confirm.ask(
        "[bold yellow]Approve this exact action?[/bold yellow]",
        default=False,
        console=console,
    )


class ApprovalManager:
    """Coordinates explicit approval and mints single-use authorization tokens."""

    def __init__(
        self,
        risk_engine: RiskEngine,
        prompt_fn: Optional[ApprovalCallback] = None,
    ) -> None:
        self.risk_engine = risk_engine
        self._prompt_fn = prompt_fn or default_console_approval

    def request_approval(
        self,
        request: ActionRequest,
        assessment: RiskAssessment,
        *,
        approved_by: str = "user",
    ) -> Optional[AuthorizationToken]:
        """Prompt user for approval on this exact action and return a single-use token if approved."""
        approved = bool(self._prompt_fn(request, assessment))
        return self.risk_engine.authorize(
            request,
            assessment,
            approved=approved,
            approved_by=approved_by,
        )
