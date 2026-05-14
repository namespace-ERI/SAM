from gizmo_runtime.tools.base_tool import BaseTool

__all__ = [
    "BaseTool",
    "GoogleScholarTool",
    "PythonTool",
    "execute_python_code",
    "execute_python_code_sync",
]


def __getattr__(name: str):
    if name == "GoogleScholarTool":
        from gizmo_runtime.tools.google_scholar_tool import GoogleScholarTool

        return GoogleScholarTool
    if name in {"PythonTool", "execute_python_code", "execute_python_code_sync"}:
        from gizmo_runtime.tools.python_tool import (
            PythonTool,
            execute_python_code,
            execute_python_code_sync,
        )

        values = {
            "PythonTool": PythonTool,
            "execute_python_code": execute_python_code,
            "execute_python_code_sync": execute_python_code_sync,
        }
        return values[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
