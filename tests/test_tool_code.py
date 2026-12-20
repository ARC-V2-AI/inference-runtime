from __future__ import annotations

import unittest

from arc_v2_inference_runtime.engine.tool_code import validate_tool_code


class ToolCodeValidationTests(unittest.TestCase):
    def test_safe_missing_import_is_added(self):
        result = validate_tool_code(
            "value = json.dumps({'ok': True})\n",
            tool_schemas={},
        )
        self.assertTrue(result.valid)
        self.assertIn("import json", result.source)
        self.assertEqual(result.repairs[0]["kind"], "add_import")

    def test_registered_tools_are_extracted(self):
        result = validate_tool_code(
            "result = tools.lookup(query='weather')\n",
            tool_schemas={"lookup": {"query": {"type": "string"}}},
        )
        self.assertTrue(result.valid)
        self.assertEqual(result.plan[0]["tool"], "lookup")
        self.assertEqual(result.plan[0]["assign_to"], ["result"])
        self.assertEqual(result.plan[0]["arguments"], {"query": "'weather'"})

    def test_unknown_tool_is_rejected(self):
        result = validate_tool_code(
            "tools.delete_everything()",
            tool_schemas={},
        )
        self.assertFalse(result.valid)
        self.assertIn("unknown_tool", {item.code for item in result.diagnostics})

    def test_dynamic_or_unbounded_loop_is_rejected(self):
        result = validate_tool_code(
            "for item in results:\n    tools.lookup(query=item)\n",
            tool_schemas={"lookup": {}},
        )
        self.assertFalse(result.valid)
        self.assertIn("unbounded_loop", {item.code for item in result.diagnostics})

    def test_iteration_limit_is_enforced(self):
        result = validate_tool_code(
            "for i in range(1000):\n    tools.lookup(query='x')\n",
            tool_schemas={"lookup": {}},
            max_iterations=10,
        )
        self.assertFalse(result.valid)
        self.assertIn("iteration_limit", {item.code for item in result.diagnostics})

    def test_filesystem_and_eval_access_are_rejected(self):
        result = validate_tool_code(
            "eval('1 + 1')\nopen('/tmp/x', 'w')\n",
            tool_schemas={},
        )
        self.assertFalse(result.valid)
        codes = {item.code for item in result.diagnostics}
        self.assertIn("forbidden_call", codes)

    def test_literal_argument_type_is_checked(self):
        result = validate_tool_code(
            "tools.lookup(limit='many')",
            tool_schemas={
                "lookup": {
                    "properties": {"limit": {"type": "integer"}},
                    "required": ["limit"],
                }
            },
        )
        self.assertFalse(result.valid)
        self.assertIn("argument_type", {item.code for item in result.diagnostics})

    def test_missing_required_and_unknown_arguments_are_reported(self):
        result = validate_tool_code(
            "tools.lookup(extra=1)",
            tool_schemas={
                "lookup": {
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                }
            },
        )
        codes = {item.code for item in result.diagnostics}
        self.assertIn("unknown_argument", codes)
        self.assertIn("missing_argument", codes)

    def test_unknown_method_call_is_rejected(self):
        result = validate_tool_code("result.exploit()", tool_schemas={})
        self.assertFalse(result.valid)
        self.assertIn("unsupported_method", {item.code for item in result.diagnostics})

    def test_unbounded_while_loop_is_rejected(self):
        result = validate_tool_code("while True:\n    pass", tool_schemas={})
        self.assertFalse(result.valid)
        self.assertIn("unbounded_loop", {item.code for item in result.diagnostics})

    def test_bounded_tool_result_slice_is_allowed(self):
        result = validate_tool_code(
            "results = tools.search(query='weather')\n"
            "for item in results[:10]:\n"
            "    tools.lookup(query=item['name'])\n",
            tool_schemas={
                "search": {"properties": {"query": {"type": "string"}}, "required": ["query"]},
                "lookup": {"properties": {"query": {"type": "string"}}, "required": ["query"]},
            },
            max_iterations=10,
        )
        self.assertTrue(result.valid)
        self.assertEqual([item["tool"] for item in result.plan], ["search", "lookup"])

    def test_tool_result_slice_requires_prior_registered_tool_output(self):
        result = validate_tool_code(
            "for item in unknown_results[:5]:\n    tools.lookup(query='x')",
            tool_schemas={"lookup": {"query": {"type": "string"}}},
            max_iterations=5,
        )
        self.assertFalse(result.valid)
        self.assertIn("unbounded_loop", {item.code for item in result.diagnostics})

    def test_huge_range_is_rejected_without_materializing(self):
        result = validate_tool_code(
            "for item in range(999999999999999999999999999999):\n    pass",
            tool_schemas={},
            max_iterations=10,
        )
        self.assertFalse(result.valid)
        self.assertIn("iteration_limit", {item.code for item in result.diagnostics})

    def test_syntax_error_is_reported_without_repair(self):
        source = "tools.lookup("
        result = validate_tool_code(source, tool_schemas={"lookup": {}})
        self.assertFalse(result.valid)
        self.assertEqual(result.source, source)
        self.assertEqual(result.diagnostics[0].code, "syntax_error")


if __name__ == "__main__":
    unittest.main()
