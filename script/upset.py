import matplotlib
matplotlib.use("Agg")  # Avoid Qt/X11; render directly to file
import matplotlib.pyplot as plt
import matplotlib as mpl

# ---- Global typography (big + bold) ----
mpl.rcParams.update({
    "font.size": 14,
    "font.weight": "bold",
    "axes.titlesize": 18,
    "axes.titleweight": "bold",
    "axes.labelsize": 14,
    "axes.labelweight": "bold",
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
})

# ---- Your panels with counts (edit with your real numbers) ----
plot_data = [
     {
        'charge': 23,
        'set_sizes': {'HyperSpec': 148907, 'HERP-0.6': 149941, 'HERP-0.7': 149925},
        'intersections': {
            ('HyperSpec', 'HERP-0.6', 'HERP-0.7'): 142866,
            ('HyperSpec', 'HERP-0.6'): 856 ,
            ('HyperSpec', 'HERP-0.7'): 2104,
            ('HERP-0.6', 'HERP-0.7'): 3923,
            ('HyperSpec',): 3061,
            ('HERP-0.6',): 2276,
            ('HERP-0.7',): 1012,
        }
    },    
     
     
    # {
    #     'charge': 2,
    #     'set_sizes': {'HyperSpec': 79419, 'HERP-0.6': 79719, 'HERP-0.7': 79832},
    #     'intersections': {
    #         ('HyperSpec', 'HERP-0.6', 'HERP-0.7'): 74549,
    #         ('HyperSpec', 'HERP-0.6'): 697,
    #         ('HyperSpec', 'HERP-0.7'): 1687,
    #         ('HERP-0.6', 'HERP-0.7'): 2844,
    #         ('HyperSpec',): 2486,
    #         ('HERP-0.6',): 1629,
    #         ('HERP-0.7',): 752,
    #     }
    # },    
    # {
    #     'charge': 3,
    #     'set_sizes': {'HyperSpec': 69488 , 'HERP-0.6': 70222, 'HERP-0.7': 70093},
    #     'intersections': {
    #         ('HyperSpec', 'HERP-0.6', 'HERP-0.7'): 68337,
    #         ('HyperSpec', 'HERP-0.6'): 159,
    #         ('HyperSpec', 'HERP-0.7'): 417,
    #         ('HERP-0.6', 'HERP-0.7'): 1079,
    #         ('HyperSpec',): 575,
    #         ('HERP-0.6',): 647,
    #         ('HERP-0.7',): 260,
    #     }
    # },
    # # Add more charge levels with same structure...
   
]

# Canonical set names used in data keys
SET_ORDER = ['HyperSpec', 'HERP-0.6', 'HERP-0.7']
CAT_ORDER = [
    ('HyperSpec', 'HERP-0.6', 'HERP-0.7'),
    ('HyperSpec', 'HERP-0.6'),
    ('HyperSpec', 'HERP-0.7'),
    ('HERP-0.6', 'HERP-0.7'),
    ('HyperSpec',),
    ('HERP-0.6',),
    ('HERP-0.7',),
]

def draw_one_panel(fig, cell, data,
                   dot_size=38, line_width=2.0, annotate=True, bar_width=0.58):
    """Draw a single UpSet-style panel into an outer GridSpec cell."""
    gs = cell.subgridspec(2, 1, height_ratios=[3, 1], hspace=0.10)
    ax_bar = fig.add_subplot(gs[0, 0])
    ax_mat = fig.add_subplot(gs[1, 0])

    # Bars
    heights = [data['intersections'].get(k, 0) for k in CAT_ORDER]
    xs = range(len(CAT_ORDER))
    ymax = max(heights) * 1.22

    bars = ax_bar.bar(xs, heights, color='black', width=bar_width, edgecolor='black', linewidth=1.2)
    ax_bar.set_ylim(0, ymax)
    ax_bar.set_xlim(-0.5, len(CAT_ORDER) - 0.5)
    ax_bar.set_xticks([])
    ax_bar.margins(x=0.10)
    ax_bar.yaxis.grid(True, linestyle=':', linewidth=1.0, alpha=0.45)
    for spine in ('top', 'right', 'bottom'):
        ax_bar.spines[spine].set_visible(False)

    # Value labels
    if annotate:
        for rect, val in zip(bars, heights):
            if val > 0:
                ax_bar.text(rect.get_x() + rect.get_width()/2.0,
                            rect.get_height() + (0.012 * ymax),
                            f"{val}",
                            ha='center', va='bottom',
                            fontsize=12, fontweight='bold', rotation=90,
                            clip_on=False)

    # Dot matrix
    ax_mat.set_xlim(-0.5, len(CAT_ORDER) - 0.5)
    ax_mat.set_ylim(-0.5, len(SET_ORDER) - 0.5)
    ax_mat.invert_yaxis()
    for xi, combo in enumerate(CAT_ORDER):
        rows = []
        for ri, s in enumerate(SET_ORDER):
            if s in combo:
                ax_mat.scatter(xi, ri, s=dot_size, color='black', zorder=3)
                rows.append(ri)
        if len(rows) > 1:
            ax_mat.plot([xi, xi], [min(rows), max(rows)],
                        color='black', linewidth=line_width, zorder=2)

    # Display labels
    display_labels = [
        'HyperSpec',
        'HERP-0.6',
        'HERP-0.7'
    ]
    ax_mat.set_yticks(range(len(SET_ORDER)))
    ax_mat.set_yticklabels(display_labels, fontsize=13, fontweight='bold')

    ax_mat.set_xticks([])
    ax_mat.tick_params(left=False, bottom=False)
    for spine in ('top', 'right', 'bottom', 'left'):
        ax_mat.spines[spine].set_visible(False)

    #ax_bar.set_title(f"Charge {data['charge']}", fontsize=18, fontweight='bold', pad=6)
    ax_bar.set_title(f" ", fontsize=18, fontweight='bold', pad=6)

def main(output_pdf="upset_charge.pdf"):
    n = len(plot_data)
    fig = plt.figure(figsize=(5.2 * n, 4.2))
    outer = fig.add_gridspec(1, n, wspace=0.38)

    for i, d in enumerate(plot_data):
        draw_one_panel(fig, outer[0, i], d,
                       dot_size=38, line_width=2.0, annotate=True, bar_width=0.58)

    fig.subplots_adjust(left=-0.1, right=0.995, top=0.92, bottom=0.14)
    plt.savefig(output_pdf, bbox_inches='tight', pad_inches=0.03)
    print(f"Wrote: {output_pdf}")

if __name__ == "__main__":
    main()
