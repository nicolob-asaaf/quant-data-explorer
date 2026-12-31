"""Change 1: the report as a PDF that prints well."""

import re

import numpy as np
import pandas as pd
import pytest

import qde

RNG = np.random.default_rng(1)
LONG = "customer_segment_according_to_the_internal_marketing_department"


def loans():
    df = pd.DataFrame({"id": range(1, 61), "issue_d": ["Dec-2015", "Jan-2016", "Feb-2016"] * 20, LONG: ["retail", "Retail ", "private"] * 20,
                       "cost $ per $": RNG.normal(100, 5, 60).round(2), "dti": [18.5, 22.0, 9.5, 14.0, 999, 30.0] * 10})
    df.loc[[3, 9, 20], "cost $ per $"] = np.nan
    return df


def pages(path):
    return [int(n) for n in re.findall(rb"/Type /Pages[^>]*?/Count (\d+)|/Count (\d+)", path.read_bytes())[0] if n][0]


def sizes(path):
    return {tuple(round(float(v)) for v in box.split()) for box in re.findall(rb"/MediaBox \[([^\]]+)\]", path.read_bytes())}


def test_report_is_still_text_and_writes_a_pdf(tmp_path):
    report = qde.explore(loans(), quiet=True).report()
    assert isinstance(report, str) and "WHAT IS WRONG" in report
    out = report.to_pdf(tmp_path / "report.pdf")
    assert out == tmp_path / "report.pdf" and out.read_bytes()[:5] == b"%PDF-"
    assert pages(out) >= 4  # summary, findings, missing values, plots
    assert sizes(out) <= {(0, 0, 595, 842), (0, 0, 842, 595)}  # A4, upright or on its side


def test_nothing_is_cut_off_in_the_findings_table():
    from qde import pdf

    d = qde.explore(loans(), quiet=True)
    laid = pdf.layout_findings(d.report()._data)
    drawn = " ".join(text for page in laid for text in page.texts)
    squeezed = re.sub(r"\s", "", drawn)
    for issue in d._issues():
        for text in (issue.message, issue.treatment, issue.examples, *map(str, issue.columns)):
            assert re.sub(r"\s", "", text.replace("`", "")) in squeezed
    for page in laid:  # every line stays inside its column and on the page
        assert all(right <= limit + 0.5 for right, limit in page.extents) and page.lowest >= page.bottom


def test_a_finding_longer_than_a_page_continues_on_the_next():
    from qde import pdf

    text = " ".join(f"word{i}" for i in range(4_000))
    laid = pdf.layout_table(["What"], [1.0], [[text]])
    assert len(laid) > 1 and " ".join(t for p in laid for t in p.texts if t != "What").split() == text.split()


def test_first_page_names_the_date_range_and_only_what_needs_action():
    from qde import pdf

    data = qde.explore(loans(), quiet=True).report()._data
    text = " ".join(pdf.first_page_lines(data))
    assert "60" in text and "2015-12-01" in text and "2016-02-01" in text
    action = [i for i in data.issues if i.priority != "just know"]
    known = [i for i in data.issues if i.priority == "just know"]
    assert action and all(i.label in text for i in action)
    assert not any(f"[{data.issues.index(i)}]" in text for i in known)


def test_it_reads_well_in_black_and_white():
    """Every text and every mark differs clearly in brightness from what it stands on."""
    from matplotlib.colors import to_rgb

    from qde import basic, pdf

    def light(colour):
        c = np.asarray(to_rgb(colour))
        return float(np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4) @ [0.2126, 0.7152, 0.0722])

    def contrast(a, b):
        hi, lo = sorted((light(a), light(b)), reverse=True)
        return (hi + 0.05) / (lo + 0.05)

    for ink in (pdf.INK, pdf.SOFT, pdf.ACCENT, pdf.SLATE, basic.QUIET):
        assert contrast(ink, "white") >= 4.5 and contrast(ink, pdf.PANEL) >= 4.5
    assert all(contrast(back, ink) >= 4.5 for back, ink in pdf.CHIP.values())
    assert contrast(basic.GONE, basic.THERE) >= 3 and contrast(pdf.ACCENT, pdf.FAINT) >= 3


@pytest.mark.parametrize("df", [
    pd.DataFrame({"x": RNG.normal(size=50)}), pd.DataFrame({"a": [1], "b": ["x"]}), pd.DataFrame({"a": []}),
    pd.DataFrame({"e": [None] * 5, "$x_1^2$": [1, 2, 3, 4, 5], "日本": list("abcde")}),
    pd.DataFrame(RNG.normal(size=(30, 60))).add_prefix("s").mask(RNG.random((30, 60)) < 0.1)])
def test_unusual_tables(df, tmp_path):
    out = qde.explore(df, quiet=True).report().to_pdf(tmp_path / "u.pdf")
    assert out.stat().st_size > 2_000


def test_clean_data_says_so_and_has_no_plots(tmp_path):
    from qde import pdf

    data = qde.explore(pd.DataFrame({"x": RNG.normal(size=200), "y": RNG.normal(size=200)}), quiet=True).report()._data
    assert pdf.flagged_columns(data) == [] and "Nothing needs action" in " ".join(pdf.first_page_lines(data))


def test_the_report_keeps_the_moment_it_was_made(tmp_path):
    d = qde.explore(loans(), quiet=True)
    report = d.report()
    d.drop("dti")
    assert "dti" in report._data.df.columns
    with pytest.raises(qde.OperationError):
        report.to_pdf(tmp_path / "nowhere" / "r.pdf")
    with pytest.raises(qde.OperationError):
        report.to_pdf(tmp_path / "r.docx")


def test_measured_widths_agree_with_matplotlib(tmp_path):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    from qde import pdf

    qde.explore(loans(), quiet=True).report().to_pdf(tmp_path / "first.pdf")
    pdf._advance.cache_clear()
    fig = Figure(dpi=72)
    renderer = FigureCanvasAgg(fig).get_renderer()
    for bold in (False, True):  # after a first report was drawn, too
        text = "Total amount funded in policy_code 1: 2,087,217 (100.0%)"
        real = fig.text(0, 0, text, fontsize=40, fontweight="bold" if bold else "normal", family="DejaVu Sans").get_window_extent(renderer).width
        assert pdf.width(text, 40, bold) == pytest.approx(real, rel=0.02)


def test_the_small_plots_are_visible_on_their_panels():
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.colors import to_rgb

    from qde import pdf

    data = qde.explore(loans(), quiet=True).report()._data
    page = pdf.plot_pages(data)[0]
    canvas = FigureCanvasAgg(pdf._draw(page, 1, 1, "x"))
    canvas.draw()
    seen = np.asarray(canvas.buffer_rgba())[:, :, :3].reshape(-1, 3)
    bars = (np.abs(seen - 255 * np.asarray(to_rgb(pdf.FILL))).max(axis=1) <= 2).sum()
    assert bars > 2_000
