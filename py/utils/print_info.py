
def print_results_table(results):
    """打印结果表格"""
    if not results:
        print("No results to display.")
        return

    headers = list(results[0].keys())
    col_widths = {}
    for h in headers:
        col_widths[h] = max(len(h), max(len(str(r[h])) for r in results))
    col_widths["Model"] = max(col_widths.get("Model", 0), 30)

    sep = "+" + "+".join("-" * (col_widths[h] + 2) for h in headers) + "+"
    header_line = "|" + "|".join(f" {h:<{col_widths[h]}} " for h in headers) + "|"

    print(f"\n{sep}")
    print(header_line)
    print(sep)
    for r in results:
        row = "|" + "|".join(f" {str(r[h]):<{col_widths[h]}} " for h in headers) + "|"
        print(row)
    print(sep)
    