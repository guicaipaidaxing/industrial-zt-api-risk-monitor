package industrial.zt.api

import rego.v1

# Industrial Zero-Trust Data-API Tiered Enforcement Policy (OPA Rego v1)
# Separates deterministic hard Zero-Trust invariants (RBAC, Line Ownership,
# Work-Order Window, OT Safety Interlock, Token TTL) from dynamic Subjective
# Logic opinion thresholds (b=belief/trust, d=disbelief/risk, u=uncertainty).

default decision := {
	"allow": false,
	"tier": "L4",
	"action": "L4_REVOKE_DENY",
	"reasons": ["default_deny"],
	"audit_level": "SIEM_CRITICAL_LOCK",
	"field_masking": true,
	"rate_limit_rps": 0,
}

# Sensitivity-aware thresholds (higher sensitivity tightens disbelief & uncertainty tolerances)
thresholds := {"d_revoke": 0.35, "d_stepup": 0.22, "u_stepup": 0.25, "d_throttle": 0.12, "u_throttle": 0.18} if {
	input.resource.sensitivity in {"L3_RECIPE_CONTROL", "L4_CORE_SECRET_PLC"}
} else := {"d_revoke": 0.50, "d_stepup": 0.32, "u_stepup": 0.38, "d_throttle": 0.16, "u_throttle": 0.24}

# Hard deterministic Zero-Trust bypass checks (cannot be overridden by ML scores)
hard_deny_reasons contains "rbac_permission_denied" if {
	allowed_roles := object.get(data.policy.role_permissions, input.action, [])
	not input.subject.role in allowed_roles
}

hard_deny_reasons contains "token_ttl_exceeded" if {
	input.context.token_age_sec > data.policy.max_token_age_sec
}

hard_deny_reasons contains "cross_line_ownership_violation" if {
	input.resource.line_id != ""
	input.subject.role != "plant_sec_admin"
	not input.resource.line_id in input.subject.allowed_lines
}

hard_deny_reasons contains "missing_active_workorder" if {
	input.resource.requires_workorder == true
	input.context.workorder_active != true
}

hard_deny_reasons contains "ot_physical_interlock_tripped" if {
	input.context.safety_interlock_ok != true
}

# Epistemic / risk reason flags derived from Subjective Logic (b, d, u)
stepup_reasons contains "subjective_disbelief_elevated" if {
	input.risk_opinion.d >= thresholds.d_stepup
}

stepup_reasons contains "high_epistemic_uncertainty_conformal_or_oov" if {
	input.risk_opinion.u >= thresholds.u_stepup
}

stepup_reasons contains "transcendent_out_of_distribution_reject" if {
	object.get(input.risk_opinion, "conformal_rejected", false) == true
}

throttle_reasons contains "mild_disbelief_rate_limit_and_mask" if {
	input.risk_opinion.d >= thresholds.d_throttle
}

throttle_reasons contains "moderate_uncertainty_mask_sensitive_fields" if {
	input.risk_opinion.u >= thresholds.u_throttle
}

# Five-level tiered enforcement decisions (priority: Hard Deny -> L4 -> L3 -> L2 -> L1 -> L0)
decision := {
	"allow": false,
	"tier": "L4",
	"action": "L4_REVOKE_DENY",
	"reasons": sort(hard_deny_reasons),
	"audit_level": "SIEM_CRITICAL_LOCK",
	"field_masking": true,
	"rate_limit_rps": 0,
} if {
	count(hard_deny_reasons) > 0
} else := {
	"allow": false,
	"tier": "L4",
	"action": "L4_REVOKE_DENY",
	"reasons": ["subjective_disbelief_critical"],
	"audit_level": "SIEM_CRITICAL_LOCK",
	"field_masking": true,
	"rate_limit_rps": 0,
} if {
	input.risk_opinion.d >= thresholds.d_revoke
} else := {
	"allow": false,
	"tier": "L3",
	"action": "L3_STEP_UP_MFA",
	"reasons": sort(stepup_reasons),
	"audit_level": "FULL_AUDIT_CHALLENGE",
	"field_masking": true,
	"rate_limit_rps": 5,
} if {
	count(stepup_reasons) > 0
} else := {
	"allow": true,
	"tier": "L2",
	"action": "L2_THROTTLE_MASK",
	"reasons": sort(throttle_reasons),
	"audit_level": "MASK_PII_RECIPE_FIELDS",
	"field_masking": true,
	"rate_limit_rps": 20,
} if {
	count(throttle_reasons) > 0
} else := {
	"allow": true,
	"tier": "L1",
	"action": "L1_ALLOW_AUDIT",
	"reasons": ["sensitive_resource_or_low_uncertainty_audit"],
	"audit_level": "ENHANCED_AUDIT_LOG",
	"field_masking": false,
	"rate_limit_rps": 100,
} if {
	l1_audit_trigger
} else := {
	"allow": true,
	"tier": "L0",
	"action": "L0_ALLOW",
	"reasons": ["high_trust_verified"],
	"audit_level": "STANDARD_TRACE",
	"field_masking": false,
	"rate_limit_rps": 500,
}

l1_audit_trigger if {
	input.risk_opinion.d >= 0.05
}

l1_audit_trigger if {
	input.risk_opinion.u >= 0.12
}

l1_audit_trigger if {
	input.resource.sensitivity in {"L3_RECIPE_CONTROL", "L4_CORE_SECRET_PLC"}
}
