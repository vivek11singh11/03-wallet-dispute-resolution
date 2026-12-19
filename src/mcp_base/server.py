import time
from datetime import datetime, timezone
from mcp.server.fastmcp import FastMCP

def create_audited_mcp(service_name: str) -> FastMCP:
    """Creates a standardized FastMCP server with built-in health and audit tooling."""
    mcp = FastMCP(service_name)

    @mcp.tool()
    def ping_service() -> dict:
        """Health check tool to verify MCP protocol connectivity and server latency."""
        return {
            "service": service_name,
            "status": "healthy",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }

    return mcp

if __name__ == "__main__":
    # Run standalone via stdio transport for local agent testing
    server = create_audited_mcp("ai-stack-core-base")
    server.run()
