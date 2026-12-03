"""Require candidate evidence to return before requesting physical execution."""

def has_preparation_request(tool_calls):
    return any(call.name == "execute_robot_action" and isinstance(call.arguments, dict)
               and isinstance(call.arguments.get("parameters"), dict)
               and call.arguments["parameters"].get("prepare_only") is True for call in tool_calls)


def requires_review_turn(call, preparing):
    if not preparing or call.name != "execute_robot_action":
        return False
    parameters = call.arguments.get("parameters") or {}
    return (call.arguments.get("action_type") != "observe"
            and not (isinstance(parameters, dict) and parameters.get("prepare_only")))
