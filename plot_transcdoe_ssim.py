#! /Users/gcwhiteshadow/anaconda3/bin/python3
from multiprocessing.sharedctypes import Value
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import scipy.interpolate
matplotlib.rcParams['text.usetex'] = False
import numpy
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D

import warnings
warnings.filterwarnings("ignore")
class RD_Curve:
    def __init__(self, data=None, index=['bpp','msssim_torch', 'msssim_iqa', 'psnrY',  'psnrU', 'psnrV', 'vmaf', 'psnr_rgb', 'msssim_rgb']):
        assert len(index) != 0
        # assert any('MS-SSIM' in s for s in index)
        assert any('bpp' in s for s in index)

        self.index = index
        self.points = np.empty((0, len(self.index)))

        '''
        PSNR | MS-SSIM | bpp | ext....
        ===========================...
             |         |     |     ...
             |         |     |     ...
             |         |     |     ...
             |         |     |     ...
        '''

        if data is not None:
            self.add_points(data)

    def add_points(self, points: list):
        points_np = numpy.array(points)
        assert ((len(points_np.shape) == 1 and points_np.shape[0] == len(self.index)) or
                (len(points_np.shape) == 2 and points_np.shape[1] == len(self.index)))

        if len(points_np.shape) == 1:
            points_np = np.expand_dims(points_np, 0)
        # for nn in points_np:
        #     nn[-1]*=100
        '''
        [   [PSNR_1, ms_ssim_1, bpp_1, ext.....],
            .
            .
            .
        ]
        '''

        self.points = np.concatenate([self.points, points_np], axis=0)

    def sorted(self):
        order = sorted(enumerate(self.bpp), key=lambda x: x[1])
        self.points = self.points[list(idx for idx, _ in order)]

    def get_series(self, index_name: str):
        assert any(index_name in s for s in self.index)
        dict_name = {self.index[i]: i for i in range(0, len(self.index))}

        return self.points[:, dict_name[index_name]].astype(np.float32)

    @property
    def msssim_torch(self):
        return self.get_series('msssim_torch')
    @property
    def msssim_iqa(self):
        return self.get_series('msssim_iqa')
    @property
    def psnrY(self):
        return self.get_series('psnrY')

    @property
    def psnrU(self):
        return self.get_series('psnrU')

    @property
    def psnrV(self):
        return self.get_series('psnrV')

    @property
    def vmaf(self):
        return self.get_series('vmaf')

    @property
    def PSNR(self):
        return self.get_series('PSNR')
    
    @property
    def psnr_rgb(self):
        return self.get_series('psnr_rgb')
    
    @property
    def msssim_rgb(self):
        return self.get_series('msssim_rgb')

    @property
    def MS_SSIM(self):
        return self.get_series('MS-SSIM')

    @property
    def MS_SSIM_dB(self):
        MS_SSIM = self.MS_SSIM
        if MS_SSIM[0] <= 1:
            return -10*np.log10(1-MS_SSIM)
        return MS_SSIM

    @property
    def bpp(self):
        return self.get_series('bpp')

    
    @property
    def bpp_store(self):
        return self.get_series('bpp_store')


def BD_RATE(R1, PSNR1, R2, PSNR2, piecewise=1, lower_bound=0):
    lR1 = np.log(R1)
    lR2 = np.log(R2)

    # integration interval
    min_int = max(min(PSNR1), min(PSNR2), lower_bound)
    max_int = min(max(PSNR1), max(PSNR2))

    # find integral
    if piecewise == 0:
        # rate method
        p1 = np.polyfit(PSNR1, lR1, 3)
        p2 = np.polyfit(PSNR2, lR2, 3)

        p_int1 = np.polyint(p1)
        p_int2 = np.polyint(p2)

        int1 = np.polyval(p_int1, max_int) - np.polyval(p_int1, min_int)
        int2 = np.polyval(p_int2, max_int) - np.polyval(p_int2, min_int)
    else:
        samples, interval = np.linspace(
            min_int, max_int, num=100, retstep=True)

        v1 = scipy.interpolate.pchip_interpolate(
            np.sort(PSNR1), lR1[np.argsort(PSNR1)], samples)
        v2 = scipy.interpolate.pchip_interpolate(
            np.sort(PSNR2), lR2[np.argsort(PSNR2)], samples)
        # Calculate the integral using the trapezoid method on the samples.
        int1 = np.trapz(v1, dx=interval)
        int2 = np.trapz(v2, dx=interval)

    # find avg diff
    avg_exp_diff = (int2-int1)/(max_int-min_int)
    avg_diff = (np.exp(avg_exp_diff)-1)*100
    return avg_diff


def BD_PSNR(R1, PSNR1, R2, PSNR2, piecewise=1):
    lR1 = np.log(R1)
    lR2 = np.log(R2)

    PSNR1 = np.array(PSNR1)
    PSNR2 = np.array(PSNR2)

    p1 = np.polyfit(lR1, PSNR1, 3)
    p2 = np.polyfit(lR2, PSNR2, 3)

    # integration interval
    min_int = max(min(lR1), min(lR2))
    max_int = min(max(lR1), max(lR2))

    # find integral
    if piecewise == 0:
        p_int1 = np.polyint(p1)
        p_int2 = np.polyint(p2)

        int1 = np.polyval(p_int1, max_int) - np.polyval(p_int1, min_int)
        int2 = np.polyval(p_int2, max_int) - np.polyval(p_int2, min_int)
    else:
        # See https://chromium.googlesource.com/webm/contributor-guide/+/master/scripts/visual_metrics.py
        lin = np.linspace(min_int, max_int, num=100, retstep=True)
        interval = lin[1]
        samples = lin[0]
        v1 = scipy.interpolate.pchip_interpolate(
            np.sort(lR1), PSNR1[np.argsort(lR1)], samples)
        v2 = scipy.interpolate.pchip_interpolate(
            np.sort(lR2), PSNR2[np.argsort(lR2)], samples)
        # Calculate the integral using the trapezoid method on the samples.
        int1 = np.trapz(v1, dx=interval)
        int2 = np.trapz(v2, dx=interval)

    # find avg diff
    avg_diff = (int2-int1)/(max_int-min_int)

    return avg_diff


class RD_Plot:
    def __init__(self, name, metric='PSNR', anchor=None, xlim=None, ylim=None, fontsize=16, figsize = (15, 11),
                 interp='linear', colors='default', styles='default', plot_upperbound=False, legend_out=False):
        # assert metric in ['PSNR', 'MS_SSIM', 'MS_SSIM_dB']
        self.legend_out = legend_out
        self.metric = metric
        self.anchor = anchor
        self.kind = interp
        plt.rcParams["font.family"] = "Times New Roman"
        matplotlib.rcParams.update({'font.size': fontsize})
        self.buffer = plt.figure(figsize=figsize, num="buf")
        self.bx = self.buffer.add_subplot(111)
        self.fig = plt.figure(figsize=figsize, num="R_D")

        self.curves = []
        self.colors = colors if colors != "default" else plt.rcParams['axes.prop_cycle'].by_key()['color']
        self.color_count = 0
        self.styles = styles if styles != "default" else ["-"]
        self.style_count = 0
        self.ax = self.fig.add_subplot(111)

        # plt.title('{} Dataset'.format(name))
        plt.xlabel("Bit-rate (bpp)", fontsize=32)
        # plt.ylabel(metric.replace('S_', 'S\_').replace("_dB", "")+"-RGB" +
        #            " (dB)" if metric in ["PSNR", "MS_SSIM_dB"] else "")
        if metric == "accuracy":
            plt.ylabel("Accuracy (%)", fontsize=32)
        elif metric == "PSNR":
            plt.ylabel("PSNR_RGB (dB)", fontsize=32)
        else:
            plt.ylabel('MS_SSIM_RGB (dB)', fontsize=32)
        plt.grid()

        if xlim is not None:
            self.ax.set_xlim(*xlim)
        if ylim is not None:
            self.ax.set_ylim(*ylim)
        

    def add_curve(self, curve: RD_Curve, label='str',
                  color=None, style=None, width=5, marker=None, markersize=12, rate='transmit'):
        curve.sorted()
        self.curves.append(curve)
        if rate=='transmit':
            bpp = curve.bpp
        else:
            bpp = curve.bpp_store
        value = getattr(curve, self.metric)
        # color=None

        if self.anchor is not None:
            # bdrate = " (%.1f)" % BD_RATE(self.anchor.bpp, getattr(self.anchor, self.metric),
            #                             bpp, value, lower_bound=0) if curve != self.anchor else " (anchor)"
            # label += bdrate
            bdmetric = BD_PSNR(self.anchor.bpp, getattr(self.anchor, self.metric),bpp, value)
            bdrate = BD_RATE(self.anchor.bpp, getattr(self.anchor, self.metric),bpp, value)
            print(f'{label:<25} | BD-Metric: {bdmetric:<5.2f} | BD-Rate: {bdrate:<6.2f}')

        if color is None:
            color = self.colors[self.color_count]
            self.color_count = (self.color_count+1) % len(self.colors)
        if style is None:
            style = self.styles[self.style_count]
            self.style_count = (self.style_count+1) % len(self.styles)
        
        
        # lbpp = np.log(bpp)
        # x = np.linspace(min(lbpp), max(lbpp), 100)
        # x = np.linspace(min(bpp), max(bpp), 100)
        # model = np.polyfit(lbpp, value, 3)
        # y = np.linspace(min(value), max(value), 100)
        # model = scipy.interpolate.interp1d(bpp, value, self.kind)
        # model = scipy.interpolate.interp1d(lbpp, value, self.kind)
        # model = scipy.interpolate.interp1d(value, np.log(bpp), self.kind)

        plt.figure('buf')
        plt.plot(bpp, value, ls=style, c=color, marker=marker, label=label,
                lw=width, markevery=5, markersize=markersize)
        # plt.plot(x, model(x), ls=style, c=color, marker=marker, label=label,
        #         lw=width, markevery=5, markersize=8)
        # plt.plot(np.exp(x), model(x), ls=style, c=color, marker=marker, label=label,
        #         lw=width, markevery=5, markersize=8)
        # plt.plot(np.exp(model(y)), y, ls=style, c=color, marker=marker, label=label,
        #         lw=width, markevery=5, markersize=8)
        # plt.plot(x, self.PolyCoefficients(np.log(x), model), ls=style, c=color, marker=marker, label=label,
        #         lw=width, markevery=5, markersize=8)
        plt.figure('R_D')
        plt.plot(bpp, value, ls=style, c=color, marker=None,
                lw=width, zorder=1, markersize=markersize)
        # plt.plot(x, model(x), ls=style, c=color, marker=None,
        #         lw=width, zorder=1)
        # plt.plot(np.exp(x), model(x), ls=style, c=color, marker=None,
        #         lw=width, zorder=1)
        # plt.plot(np.exp(model(y)), y, ls=style, c=color, marker=None,
        #         lw=width, zorder=1)
        # plt.plot(x, self.PolyCoefficients(np.log(x), model), ls=style, c=color, marker=None,
                # lw=width, zorder=1)

        if marker is not None:
            plt.scatter(bpp, value, c=color,
                        marker=marker, zorder=2, s = markersize*10)

    def PolyCoefficients(self, x, coeffs):
        """ Returns a polynomial for ``x`` values for the ``coeffs`` provided.

        The coefficients must be in ascending order (``x**0`` to ``x**o``).
        """
        o = len(coeffs)
        y = 0
        for i in range(o):
            y += coeffs[i]*x**(o-1-i)
        return y

    def plot_curves(self):
        pass

    def add_legend(self, twocols=False, gen=False):
        handles, labels = self.bx.get_legend_handles_labels()
        if twocols:
            handles = handles[:-(len(labels)-1)//2][::-1] + handles[-(len(labels)-1)//2:]
            labels = labels[:-(len(labels)-1)//2][::-1] + labels[-(len(labels)-1)//2:]
        elif gen:
            handles = [Line2D([],[],color='blue', lw=5) ,Line2D([],[],color='forestgreen', lw=5, ls='-'),Line2D([],[],color='red', lw=5, ls='-'), Line2D([],[],color='gray', lw=3, ls='-'), Line2D([],[],color='gray', lw=3, ls=':')]
            labels = labels[::-1][:3] + ['Test on ResNet50', "Test on VGG19"]
        else:
            handles = handles
            labels = labels
        if not self.legend_out:
            leg = self.ax.legend(handles, labels, loc='best', prop={'size': 32}, ncol=2 if twocols else 1, columnspacing=-2.7, handlelength=2.5)
        else:
            leg = self.ax.legend(handles, labels,loc='center left', bbox_to_anchor=(1, 0.5), fancybox=True, shadow=True, ncol=1)
            # leg = self.ax.legend(handles, labels,loc='upper center', bbox_to_anchor=(0.5, -0.05),fancybox=True, shadow=True, ncol=4)
        return leg

    def plot(self):
        for c in self.curves:
            pass
        self.add_legend()
        plt.show()

    def save_figure(self, filename, plot_upperbound=None, right_align=False, twocolumn_legend=None, gen=False):
        if plot_upperbound is not None:
            plt.figure('buf')
            plt.axhline(plot_upperbound, color='gray',linestyle='--', label='Uncompressed')
            plt.figure('R_D')
            plt.axhline(plot_upperbound, color='gray',linestyle='--', label='Uncompressed')

        twocolumn = False
        if twocolumn_legend is not None:
            for aa in range(len(twocolumn_legend)):
                plt.figure('buf')
                plt.plot(np.nan, np.nan, '.', ms=0,label=twocolumn_legend[aa])
                plt.figure('R_D')
                plt.plot(np.nan, np.nan, '.', ms=0,label=twocolumn_legend[aa])
            twocolumn = True
        if self.legend_out:
            box = self.ax.get_position()
            self.ax.set_position([box.x0, box.y0 + box.height, box.width * 0.95, box.height])
        legend_obj = self.add_legend(twocolumn, gen)
        if right_align:
            plt.figure('R_D')
            renderer = plt.gcf().canvas.get_renderer()
            max_shift = max([t.get_window_extent(renderer).width for t in legend_obj.get_texts()])
            for t in legend_obj.get_texts()[:-1]:
                t.set_ha('right')  # ha is alias for horizontalalignment
                temp_shift = max_shift - t.get_window_extent().width
                t.set_position((temp_shift, 0))

        # print(plt.gca().get_xlim(), plt.gca().get_ylim())
        plt.savefig(filename,bbox_inches='tight')
        plt.close(self.fig)
        plt.close(self.buffer)

	

# TIC = RD_Curve([
# [0.126473, 28.3712, None],
# [0.196647, 29.8196, None],
# [0.29853,  31.4325, None],
# [0.442259, 33.187, None],
# [0.643021, 35.1133, None],
# [0.919902, 37.0809, None],
# # [1.24383, 39.0473, None],
# # [1.63141, 40.9644, None],
# ])



# TIC_SSIM = RD_Curve([
# [0.109788, 25.4122, 0.941778],
# [0.16591,  26.5341,  0.960669],
# [0.247773, 27.6786, 0.974065],
# [0.350902, 28.7381, 0.982058],
# # ])

# bmshj2018_ssim = RD_Curve([
# [0.109133, 24.8685, 0.934745],
# [0.166637, 25.9854, 0.95508],
# [0.247182, 27.0722, 0.970684],
# [0.348597, 28.1131, 0.98063],	
# [0.472566, 28.9921, 0.986602],
# [0.635655, 30.2198, 0.990659],
# ])

# bmshj2018 = RD_Curve([
# [0.131123, 27.5817, 0.917376],
# [0.208698, 29.197,  0.94206],
# [0.319482, 30.9716, 0.96106],
# [0.477692, 32.8391, 0.974881],
# [0.667178, 34.5263, 0.983561],
# [0.937224, 36.743,  0.989249],
# ])

################ HP->TIC ################

# hp_tic_tran_adapter = RD_Curve([ #loss A
# [0.131122,27.4234, 2.92179],
# [0.208697, 29.0226, 2.68751],
# [0.319482, 30.4043, 3.46752],
# # [0.477692, 31.4062, 3.96212],
# [0.477692, 31.7358, None], #re
# # [0.667176, 34.1877, None],
# [0.667176, 34.0106, None], #re
# [0.937224, 35.4833, 7.57006],
# [1.25657, 36.6733, 4.01651],
# [1.65633,38.6095, 4.19034],
# ])


# hp_tic_tran_adapter_sfma = RD_Curve([
# [0.131123, 27.6199, None], #1
# [0.208698, 29.2822, None], #2
# [0.319482, 31.057, None],
# [0.477692, 32.401, None],  #4
# [0.667178, 34.7008, None],
# [0.937224, 36.1689, None],  #6
# [1.25657, 38.1679, None], #7 re
# [1.65633, 39.6346, None],  #8
# ])

# hpssim_tic_tran_adapter_sfma = RD_Curve([
# [0.166637, 26.2022, 0.95687],
# [0.348597, 27.72, 0.980386],
# [0.635655, 28.9093, 0.989961],
# ])

# hpssim_hp_tran_adapter = RD_Curve([
# [0.166637, 25.9925, 0.947929],
# [0.348597, 27.8692, 0.975726],
# [0.635655, 29.0223, 0.981693],
# ])

# hp_hpssim_tran_adapter = RD_Curve([
# [0.208698, 26.4901, 0.915905],
# [0.477692, 27.2937, 0.935208],
# [0.937224, 30.6408, 0.977239],
# ])

# transcode_adapter_v2_quality_TIC_HPssim = RD_Curve([
# [0.442258, 27.082, 0.935723],
# [0.919904, 29.879, 0.971386],
# ])



############## JPEGAI #################


# jpegai = RD_Curve([
# # # [0.09531572129991318, 26.184484, 0.9184460962812105],
# # # [0.4552400377061632, 31.49105, 0.975805809100469],
# # # [1.001610649956597,  35.50963, 0.9898376986384392],
# # # [1.2043151855468748, 36.27797, 0.9920239125688871]

# [0.09159766303168403, 26.420565, 0.9213261927167574],
# [0.4394344753689235,  31.830574, 0.9778751134872437],
# [1.0406917995876737,  36.240223, 0.9911048163970312],
# [1.2637625800238714,  37.156677, 0.9929822633663813],
# ])
# # [2.3275714450412326,  39.543144, 0.9967398221294085]


# # [0.15166473388671878, 27.817625, 0.9374684716264406],
# # [0.3092600504557291,  30.229853, 0.9646281575163206],
# # [0.4486372205946181,  31.67348, 0.9743183702230453],
# # [0.6092232598198785,  33.061672, 0.9807332754135132],
# # [0.7575768364800348,  34.08915, 0.9848486557602882],
# # [0.9007992214626737,  34.98128, 0.9878494416673979]
# ])


# Transcode_JAI_TICsfma = RD_Curve([
# [0.09159766303168403, 26.5875, 0.924108],
# [0.4394344753689235,  31.9342, 0.978003],
# [1.0406917995876737,  35.8565, 0.990501],
# ])


# Transcode_JAI_TIC = RD_Curve([
# [0.09159766303168403,   26.4176, 0.921124],
# [0.4394344753689235,    31.5203, 0.975818],
# [1.0406917995876737,    35.2897, 0.989386],
# ])



# jpegai_te = RD_Curve([
# [0.09946264119636994, np.float32(26.338587), 0.9321562037911526],
# [0.43737512970769254, np.float32(31.184145), 0.9779912898706835],
# [1.0399202044180433,  np.float32(35.104828), 0.9897945883662201],
# [1.256974593402807,   np.float32(35.848984), 0.9914042727891789]])


# HP_te = RD_Curve([
# [ 0.15806759273085802,  27.048826954876894,0.9300682239754255,],
# [0.5152700729183439, 32.00997230934763, 0.9764381231263627,],
# [1.0163450754806191, 35.53689498494713, 0.9890182337095571],
# ])


# bpp, 'msssim_torch', 'msssim_iqa', 'psnrY, psnru, psnrV,'vmaf'
HP_kodak_jpegaieval = np.array([
[0.13129679361979163, 0.925978365043799, 0.9241540133953094, 27.979507161751147, 38.70558823463319, 38.35974993002666, 57.370377375000004, 27.5817, 0.91737] ,
[0.20889282226562497, 0.9493009597063065, 0.9482758641242981, 29.60236639954161, 40.456566648129936, 40.07344693913972, 67.55586820833334, 29.197,  0.94206] ,
[0.3198513454861111, 0.9666180362304052, 0.9660362576444944, 31.369455532947143, 42.11903344891518, 41.73489917293231, 75.717809875, 30.9716, 0.96106] ,
[0.47840033637152773, 0.9791121035814285, 0.9787686715523402, 33.306289268922065, 43.24571252872911, 43.05390698305427, 82.35078783333334, 32.8391, 0.97488] ,
[0.650008491847826, 0.9867897111436595, 0.9865995127221813, 35.163414545696135, 44.2130207706745, 44.13386580564389, 87.08069704347825, 34.5263, 0.98356] ,
[0.9388020833333334, 0.9917201648155848, 0.9916137903928757, 37.42412602389461, 45.521716565613964, 45.55815384031265, 90.68902420833332, 36.743,  0.98924] ,
])

JAI_kodak_jpegaieval = np.array([
[0.09159766303168398, 0.9432185490926107, 0.9427379717429479, 27.349095742206572, 37.24395500720302, 36.653097316122185, 65.18062841666666,26.420565, 0.9213261927167574] ,
[0.4394344753689236, 0.989177276690801, 0.9891324266791344, 33.21861198593205, 41.386787772922574, 40.64426295902309, 91.80694125000001,31.830574, 0.9778751134872437] ,
[1.0406917995876737, 0.9959913417696953, 0.9959771285454432, 37.805684409084265, 44.37001495903396, 45.32137100967572, 95.95821308333332,36.240223, 0.9911048163970312] ,
[1.2637625800238717, 0.9971160118778547, 0.9971063087383906, 38.85351861644158, 44.966128700376494, 46.02923928670717, 96.591226,37.156677, 0.9929822633663813] ,
# [2.3275714450412326, 0.9987996568282446, 0.9987935970226923, 41.01738415730606, 47.721072550328955, 49.29884497510786, 97.201701125] ,
])

HP_ssim_kodak_jpegaieval = np.array([
[0.10943942599826385, 0.9434230973323187, 0.9411488994956017, 25.256457591383338, 34.44156572180725, 35.03059044307232, 49.042850375, 24.8685, 0.93474] ,
[0.16694810655381942, 0.9614252746105194, 0.9600541020433108, 26.215521528804427, 36.34810211399102, 36.47401592121427, 57.49783395833333, 25.9854, 0.95508] ,
[0.24813164605034718, 0.9753059223294258, 0.9746308550238609, 27.32195388848238, 38.82608166602342, 38.12221865988189, 67.19653491666666, 27.0722, 0.97068] ,
[0.34955512152777773, 0.9840487142403921, 0.9836860050757726, 28.341092292422218, 40.61913030658166, 40.474141471817056, 74.140195625, 28.1131, 0.98063] ,
[0.4735446506076389, 0.9891297742724419, 0.9889440735181173, 29.2246060487977, 42.36789402139045, 42.07209320076412, 79.66228629166666, 28.9921, 0.98660] ,
[0.6379564073350694, 0.9924810950954756, 0.9923713008562723, 30.442181860904345, 43.637086652954046, 43.72941618518475, 83.6130095, 30.2198, 0.99065] ,
# [0.858795166015625, 0.9950828130046526, 0.9950231115023295, 31.884768004237884, 44.825309720454364, 44.75631904734496, 88.72295079166666] ,
# [1.159823947482639, 0.996802419424057, 0.9967652708292007, 33.424999980343806, 46.00534428253815, 46.10158230015537, 90.40022162499999] ,
])

TIC_kodak_jpegaieval = np.array([
[0.126473, 0.9304107402761778, 0.9291285003225008, 28.703888697150052, 40.40499046325908, 39.98132103471829, 61.36439391666667, 28.3712, 0.923719] ,
[0.196647, 0.9521584585309029, 0.951337364812692, 30.189184919799136, 41.597240970255974, 41.176592710835145, 69.89581479166667,29.8196, 0.94636] ,
[0.29853,  0.9684978723526001, 0.9680468564232191, 31.835554775322723, 42.955721450114, 42.54984693946843, 78.49082695833333,   31.4325, 0.963722] ,
[0.442259, 0.9796821549534798, 0.9793860937158266, 33.653901818455466, 44.10345394912979, 43.748625169750426, 84.33977395833334,33.187,  0.975876] ,
[0.643021, 0.9867926761507988, 0.986608068148295, 35.66560767898505, 45.253626284757566, 44.999428626282416, 88.43551054166666, 35.1133, 0.983767] ,
[0.919902, 0.9914106329282125, 0.9913054878513018, 37.746334163217135, 46.325076922707446, 46.1801838993498, 91.00424904166665, 37.0809, 0.989049] ,
])

TIC_SSIM_kodak_jpegaieval = np.array([
[0.109788, 0.9483454550306002, 0.9468958079814911, 25.71600084488207, 36.67305262861225, 36.89889688359061, 53.89714404166667, 25.4122, 0.941778] ,
[0.16591, 0.965681234995524, 0.9649167681733767, 26.83829855911217, 38.561604533227246, 39.230821635571694, 65.29757675, 26.5341,  0.96066] ,
[0.247773, 0.9779298404852549, 0.9774780596295992, 27.968098171537473, 40.371973171597, 40.44750302571983, 72.59659037499999, 27.6786, 0.974065] ,
[0.350902, 0.98508320748806, 0.9848305284976959, 29.021570589728782, 42.05724119932899, 41.9274123492473, 79.86799233333333, 28.7381, 0.982058] ,
])

Transcode_JAI_TICsfma_jpegaieval = np.array([
[0.09159766303168398, 0.9441698764761289, 0.9434519832332929, 27.4971465623118, 37.162058326831556, 36.72010517898921, 61.246939499999996,26.5875, 0.924108] ,
[0.4394344753689236, 0.9887389168143272, 0.9886521572868029, 33.2518891355558, 41.38070316380944, 40.84896995416779, 87.61983829166667,31.9342, 0.978003] ,
[1.0406917995876737, 0.9950323402881622, 0.9949981098373731, 37.107527838477736, 44.574014712596174, 45.456501385603595, 92.68351708333334,35.8565, 0.990501] ,
])

Transcode_JAI_TIC_jpegaieval = np.array([
[0.09159766303168398, 0.9420437986652056, 0.9411394000053406, 27.344978326553214, 36.92950248728211, 36.58421011810581, 59.666732125, 26.4176, 0.921124] ,
[0.4394344753689236,  0.986802950501442, 0.9866204609473547, 32.70816427717845, 41.28301594342556, 40.70542412846502, 84.89448191666666, 31.5203, 0.975818] ,
[1.0406917995876737,  0.9941412036617597, 0.9940823912620544, 36.39727513878852, 44.18700906277261, 44.94097267430254, 91.79768, 35.2897, 0.989386] ,
])

Transcode_JAI_HP_jpegaieval = np.array([	
[0.09159766303168398, 0.9389774948358536, 0.9381009191274643, 27.201360436041725, 36.41923067027317, 36.02261103964525, 56.580279875, 26.1877, 0.915889] ,
[0.4394344753689236,  0.9863266994555792, 0.986192968984445, 32.524000455268116, 40.35683634547528, 39.90985615678281, 85.09528879166668, 31.1552, 0.973285] ,
[1.0406917995876737,  0.9938280060887337, 0.9937514464060465, 36.02705893975656, 43.46353507441561, 44.12890016565817, 89.62764204166666, 34.8312, 0.988244] ,
])


Transcode_JAI_HPsfma_jpegaieval = np.array([	
[0.09159766303168398,  0.9416289875904719, 0.9408688644568125, 27.319710714596795, 36.66820347100631, 36.184703330540316, 58.78445020833333, 26.327, 0.918616] ,
[0.4394344753689236,   0.9879355902473131, 0.987834466000398, 32.80165365803764, 40.515789318530985, 40.02710950321481, 88.31640641666667, 31.3781, 0.975083] ,
[1.0406917995876737,   0.9939238900939623, 0.9938788264989853, 35.62355590293728, 43.07492230837454, 43.905005421919604, 91.39807004166666, 34.3777, 0.987874] ,
])

HP_kodak_jpegaieval_rd = RD_Curve(HP_kodak_jpegaieval)
JAI_kodak_jpegaieval_rd = RD_Curve(JAI_kodak_jpegaieval)
HP_ssim_kodak_jpegaieval_rd = RD_Curve(HP_ssim_kodak_jpegaieval)
TIC_kodak_jpegaieval_rd = RD_Curve(TIC_kodak_jpegaieval)
TIC_SSIM_kodak_jpegaieval_rd = RD_Curve(TIC_SSIM_kodak_jpegaieval)
Transcode_JAI_TICsfma_jpegaieval_rd = RD_Curve(Transcode_JAI_TICsfma_jpegaieval)
Transcode_JAI_TIC_jpegaieval_rd = RD_Curve(Transcode_JAI_TIC_jpegaieval)
Transcode_JAI_HP_jpegaieval_rd = RD_Curve(Transcode_JAI_HP_jpegaieval)
Transcode_JAI_HPsfma_jpegaieval_rd = RD_Curve(Transcode_JAI_HPsfma_jpegaieval)

colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
def jpegaieval_plot(metric=1):
    idx2met = {0: 'bpp', 1: 'msssim_torch', 2: 'msssim_iqa', 3: 'psnrY', 4: 'psnrU', 5: 'psnrV', 6: 'vmaf'}
    fig = plt.figure(figsize=(15, 11))
    plt.plot(JAI_kodak_jpegaieval[:,0], JAI_kodak_jpegaieval[:,metric], label='JPEGAI', marker='o', linestyle='-', color=colors[0], linewidth=5, markersize=12)
    plt.plot(HP_kodak_jpegaieval[:,0], HP_kodak_jpegaieval[:,metric], label='ScaleHyperprior (MSE)', marker='o', linestyle='-', color=colors[1], linewidth=5, markersize=12)
    plt.plot(HP_ssim_kodak_jpegaieval[:,0], HP_ssim_kodak_jpegaieval[:,metric], label='ScaleHyperprior (MS-SSIM)', marker='o', linestyle='-', color=colors[2], linewidth=5, markersize=12)
    plt.plot(TIC_kodak_jpegaieval[:,0], TIC_kodak_jpegaieval[:,metric], label='TIC (MSE)', marker='o', linestyle='-', color=colors[4], linewidth=5, markersize=12)
    plt.plot(TIC_SSIM_kodak_jpegaieval[:,0], TIC_SSIM_kodak_jpegaieval[:,metric], label='TIC (MS-SSIM)', marker='o', linestyle='-', color=colors[5], linewidth=5, markersize=12)

    plt.plot(Transcode_JAI_TICsfma_jpegaieval[:,0], Transcode_JAI_TICsfma_jpegaieval[:,metric], label='Transcode TIC (SFMA)', marker='o', linestyle='-', color=colors[3], linewidth=5, markersize=12)
    plt.plot(Transcode_JAI_TIC_jpegaieval[:,0], Transcode_JAI_TIC_jpegaieval[:,metric], label='Transcode TIC', marker='o', linestyle='--', color=colors[3], linewidth=5, markersize=12)
    plt.xlabel("Bit-rate (bpp)", fontsize=34)
    plt.ylabel(idx2met[metric], fontsize=34)
    plt.legend(fontsize=28)
    plt.grid(True)
    plt.savefig(f'kodak_jpegaieval_{idx2met[metric]}.png', bbox_inches='tight')

def jpegai_subplot():
    idx2met = {0: 'bpp', 1: 'msssim_torch', 2: 'msssim_iqa', 3: 'psnrY', 4: 'psnrU', 5: 'psnrV', 6: 'vmaf', 7: 'psnr_rgb', 8: 'msssim_rgb'}
    labels = {1: 'MS-SSIM (YUV)', 3: 'PSNR-Y', 6: 'VMAF (YUV)', 7: 'PSNR (RGB)', 8: 'MS-SSIM (RGB)'}
    
    plt.figure(figsize=(25,7))
    plt.rcParams["font.family"] = "Times New Roman"
    matplotlib.rcParams.update({'font.size': 25})
    lw = 4.5
    ms = 12

    metric = 1
    plt.subplot(1,4,1)
    plt.plot(JAI_kodak_jpegaieval[:,0], JAI_kodak_jpegaieval[:,metric], label='JPEG-AI Original', marker='o', linestyle='-', color=colors[0], linewidth=5, markersize=12)
    plt.plot(TIC_kodak_jpegaieval[:,0], TIC_kodak_jpegaieval[:,metric], label='TIC Original', marker='o', linestyle='-', color=colors[1], linewidth=5, markersize=12)
    plt.plot(Transcode_JAI_TIC_jpegaieval[:,0], Transcode_JAI_TIC_jpegaieval[:,metric], label='AdaTrans', marker='o', linestyle='--', color=colors[2], linewidth=5, markersize=12)
    plt.plot(Transcode_JAI_TICsfma_jpegaieval[:,0], Transcode_JAI_TICsfma_jpegaieval[:,metric], label='AdaTrans (SFMA)', marker='o', linestyle='-', color=colors[3], linewidth=5, markersize=12)
    plt.xlabel("Bit-rate (bpp)", fontsize=28)
    plt.ylabel(labels[metric], fontsize=28)
    plt.grid(True)
    plt.legend(loc='center left', bbox_to_anchor=(0.26, -0.22), fancybox=True, shadow=True, ncol=5)

    
    metric = 6
    plt.subplot(1,4,2)
    plt.plot(JAI_kodak_jpegaieval[:,0], JAI_kodak_jpegaieval[:,metric], label='JPEG-AI Original', marker='o', linestyle='-', color=colors[0], linewidth=5, markersize=12)
    plt.plot(TIC_kodak_jpegaieval[:,0], TIC_kodak_jpegaieval[:,metric], label='TIC Original', marker='o', linestyle='-', color=colors[1], linewidth=5, markersize=12)
    plt.plot(Transcode_JAI_TIC_jpegaieval[:,0], Transcode_JAI_TIC_jpegaieval[:,metric], label='AdaTrans', marker='o', linestyle='--', color=colors[2], linewidth=5, markersize=12)
    plt.plot(Transcode_JAI_TICsfma_jpegaieval[:,0], Transcode_JAI_TICsfma_jpegaieval[:,metric], label='AdaTrans (SFMA)', marker='o', linestyle='-', color=colors[3], linewidth=5, markersize=12)
    plt.xlabel("Bit-rate (bpp)", fontsize=28)
    plt.ylabel(labels[metric], fontsize=28)
    plt.grid(True)

    
    metric = 7
    plt.subplot(1,4,3)
    plt.plot(JAI_kodak_jpegaieval[:,0], JAI_kodak_jpegaieval[:,metric], label='JPEG-AI Original', marker='o', linestyle='-', color=colors[0], linewidth=5, markersize=12)
    plt.plot(TIC_kodak_jpegaieval[:,0], TIC_kodak_jpegaieval[:,metric], label='TIC Original', marker='o', linestyle='-', color=colors[1], linewidth=5, markersize=12)
    plt.plot(Transcode_JAI_TIC_jpegaieval[:,0], Transcode_JAI_TIC_jpegaieval[:,metric], label='AdaTrans', marker='o', linestyle='--', color=colors[2], linewidth=5, markersize=12)
    plt.plot(Transcode_JAI_TICsfma_jpegaieval[:,0], Transcode_JAI_TICsfma_jpegaieval[:,metric], label='AdaTrans (SFMA)', marker='o', linestyle='-', color=colors[3], linewidth=5, markersize=12)
    plt.xlabel("Bit-rate (bpp)", fontsize=28)
    plt.ylabel(labels[metric], fontsize=28)
    plt.grid(True)

    
    metric = 8
    plt.subplot(1,4,4)
    plt.plot(JAI_kodak_jpegaieval[:,0], JAI_kodak_jpegaieval[:,metric], label='JPEG-AI Original', marker='o', linestyle='-', color=colors[0], linewidth=5, markersize=12)
    plt.plot(TIC_kodak_jpegaieval[:,0], TIC_kodak_jpegaieval[:,metric], label='TIC Original', marker='o', linestyle='-', color=colors[1], linewidth=5, markersize=12)
    plt.plot(Transcode_JAI_TIC_jpegaieval[:,0], Transcode_JAI_TIC_jpegaieval[:,metric], label='AdaTrans', marker='o', linestyle='--', color=colors[2], linewidth=5, markersize=12)
    plt.plot(Transcode_JAI_TICsfma_jpegaieval[:,0], Transcode_JAI_TICsfma_jpegaieval[:,metric], label='AdaTrans (SFMA)', marker='o', linestyle='-', color=colors[3], linewidth=5, markersize=12)
    plt.xlabel("Bit-rate (bpp)", fontsize=28)
    plt.ylabel(labels[metric], fontsize=28)
    plt.grid(True)

    plt.tight_layout()
    plt.subplots_adjust(wspace=0.3)
    plt.savefig(f'JAI_TIC.png', bbox_inches='tight')


def jpegai_hp_subplot():
    idx2met = {0: 'bpp', 1: 'msssim_torch', 2: 'msssim_iqa', 3: 'psnrY', 4: 'psnrU', 5: 'psnrV', 6: 'vmaf', 7: 'psnr_rgb', 8: 'msssim_rgb'}
    labels = {1: 'MS-SSIM (YUV)', 3: 'PSNR-Y', 6: 'VMAF (YUV)', 7: 'PSNR (RGB)', 8: 'MS-SSIM (RGB)'}
    
    plt.figure(figsize=(25,7))
    plt.rcParams["font.family"] = "Times New Roman"
    matplotlib.rcParams.update({'font.size': 25})
    lw = 4.5
    ms = 12

    metric = 1
    plt.subplot(1,4,1)
    plt.plot(JAI_kodak_jpegaieval[:,0], JAI_kodak_jpegaieval[:,metric], label='JPEG-AI Original', marker='o', linestyle='-', color=colors[0], linewidth=5, markersize=12)
    plt.plot(HP_kodak_jpegaieval[:,0], HP_kodak_jpegaieval[:,metric], label='HP Original', marker='o', linestyle='-', color=colors[1], linewidth=5, markersize=12)
    plt.plot(Transcode_JAI_HP_jpegaieval[:,0], Transcode_JAI_HP_jpegaieval[:,metric], label='AdaTrans', marker='o', linestyle='--', color=colors[2], linewidth=5, markersize=12)
    plt.plot(Transcode_JAI_HPsfma_jpegaieval[:,0], Transcode_JAI_HPsfma_jpegaieval[:,metric], label='AdaTrans (SFMA)', marker='o', linestyle='-', color=colors[3], linewidth=5, markersize=12)
    plt.xlabel("Bit-rate (bpp)", fontsize=28)
    plt.ylabel(labels[metric], fontsize=28)
    plt.grid(True)
    plt.legend(loc='center left', bbox_to_anchor=(0.26, -0.22), fancybox=True, shadow=True, ncol=5)

    
    metric = 6
    plt.subplot(1,4,2)
    plt.plot(JAI_kodak_jpegaieval[:,0], JAI_kodak_jpegaieval[:,metric], label='JPEG-AI Original', marker='o', linestyle='-', color=colors[0], linewidth=5, markersize=12)
    plt.plot(HP_kodak_jpegaieval[:,0], HP_kodak_jpegaieval[:,metric], label='HP Original', marker='o', linestyle='-', color=colors[1], linewidth=5, markersize=12)
    plt.plot(Transcode_JAI_HP_jpegaieval[:,0], Transcode_JAI_HP_jpegaieval[:,metric], label='AdaTrans', marker='o', linestyle='--', color=colors[2], linewidth=5, markersize=12)
    plt.plot(Transcode_JAI_HPsfma_jpegaieval[:,0], Transcode_JAI_HPsfma_jpegaieval[:,metric], label='AdaTrans (SFMA)', marker='o', linestyle='-', color=colors[3], linewidth=5, markersize=12)
    plt.xlabel("Bit-rate (bpp)", fontsize=28)
    plt.ylabel(labels[metric], fontsize=28)
    plt.grid(True)

    
    metric = 7
    plt.subplot(1,4,3)
    plt.plot(JAI_kodak_jpegaieval[:,0], JAI_kodak_jpegaieval[:,metric], label='JPEG-AI Original', marker='o', linestyle='-', color=colors[0], linewidth=5, markersize=12)
    plt.plot(HP_kodak_jpegaieval[:,0], HP_kodak_jpegaieval[:,metric], label='HP Original', marker='o', linestyle='-', color=colors[1], linewidth=5, markersize=12)
    plt.plot(Transcode_JAI_HP_jpegaieval[:,0], Transcode_JAI_HP_jpegaieval[:,metric], label='AdaTrans', marker='o', linestyle='--', color=colors[2], linewidth=5, markersize=12)
    plt.plot(Transcode_JAI_HPsfma_jpegaieval[:,0], Transcode_JAI_HPsfma_jpegaieval[:,metric], label='AdaTrans (SFMA)', marker='o', linestyle='-', color=colors[3], linewidth=5, markersize=12)
    plt.xlabel("Bit-rate (bpp)", fontsize=28)
    plt.ylabel(labels[metric], fontsize=28)
    plt.grid(True)

    
    metric = 8
    plt.subplot(1,4,4)
    plt.plot(JAI_kodak_jpegaieval[:,0], JAI_kodak_jpegaieval[:,metric], label='JPEG-AI Original', marker='o', linestyle='-', color=colors[0], linewidth=5, markersize=12)
    plt.plot(HP_kodak_jpegaieval[:,0], HP_kodak_jpegaieval[:,metric], label='HP Original', marker='o', linestyle='-', color=colors[1], linewidth=5, markersize=12)
    plt.plot(Transcode_JAI_HP_jpegaieval[:,0], Transcode_JAI_HP_jpegaieval[:,metric], label='AdaTrans', marker='o', linestyle='--', color=colors[2], linewidth=5, markersize=12)
    plt.plot(Transcode_JAI_HPsfma_jpegaieval[:,0], Transcode_JAI_HPsfma_jpegaieval[:,metric], label='AdaTrans (SFMA)', marker='o', linestyle='-', color=colors[3], linewidth=5, markersize=12)
    plt.xlabel("Bit-rate (bpp)", fontsize=28)
    plt.ylabel(labels[metric], fontsize=28)
    plt.grid(True)

    plt.tight_layout()
    plt.subplots_adjust(wspace=0.3)
    plt.savefig(f'JAI_HP.png', bbox_inches='tight')

def jpegai_rd(metric=1):
    idx2met = {0: 'bpp', 1: 'msssim_torch', 2: 'msssim_iqa', 3: 'psnrY', 4: 'psnrU', 5: 'psnrV', 6: 'vmaf', 7: 'psnr_rgb', 8: 'msssim_rgb'}
    fig_plot = RD_Plot("Imagenet", metric=idx2met[metric],
                        anchor=JAI_kodak_jpegaieval_rd, fontsize=34,
                        interp='cubic', styles=['-', '--', '-.', ":"])
    fig_plot.add_curve(JAI_kodak_jpegaieval_rd, label='JPEG-AI Original',style='-', marker='o')
    # fig_plot.add_curve(HP_kodak_jpegaieval_rd, label='HP', marker='o', style='-', color=colors[1], width=5, markersize=12)
    fig_plot.add_curve(TIC_kodak_jpegaieval_rd, label='TIC', marker='o', style='-', color=colors[4], width=5, markersize=12)
    fig_plot.add_curve(Transcode_JAI_TIC_jpegaieval_rd, label='AdaTrans', marker='o', style='--', color=colors[3], width=5, markersize=12)
    fig_plot.add_curve(Transcode_JAI_TICsfma_jpegaieval_rd, label='AdaTrans (SFMA)', marker='o', style='-', color=colors[3], width=5, markersize=12)
    fig_plot.save_figure(f"JAI_yuv_rd_{idx2met[metric]}.png")


dcolors = plt.rcParams['axes.prop_cycle'].by_key()['color']


def main_plot(mode="accuracy"):
    fig_plot = RD_Plot("Imagenet", metric="PSNR",
                        anchor=None, fontsize=34,
                        interp='cubic', styles=['-', '--', '-.', ":"])
    # fig_plot.add_curve(jpegai, label='JPEGAI',style='-', marker='o')
    fig_plot.add_curve(bmshj2018, label='ScaleHyperprior (MSE)',style='-', marker='o')
    fig_plot.add_curve(bmshj2018_ssim, label='ScaleHyperprior (SSIM)',style='-', marker='o')


    # fig_plot.add_curve(Transcode_JAI_TICsfma, label='Transcode TIC (SFMA)',style='-',marker='o')
    # fig_plot.add_curve(Transcode_JAI_TIC, label='Transcode TIC',style='--', color=colors[3], marker='o')
    # fig_plot.add_curve(TIC, label='TIC',style='-',marker='o')

    # fig_plot.add_curve(hp_tic_tran_retrained, label='(2) HP->TIC (Retrained)',style='-', marker='o')
    # fig_plot.add_curve(hp_tic_tran, label='(1) HP->TIC',style='--', marker='o')

    fig_plot.add_curve(hpssim_tic_tran_adapter_sfma, label='Transcode_HP(SSIM)_TIC',style='-', marker='o')
    fig_plot.add_curve(hpssim_hp_tran_adapter, label='Transcode_HP(SSIM)_HP',style='-', marker='o')
    fig_plot.add_curve(hp_hpssim_tran_adapter, label='Transcode_HP_HP(SSIM)',style='-', marker='o')
    # fig_plot.add_curve(transcode_adapter_v2_quality_TIC_HPssim, label='Transcode_TIC_HP(SSIM)',style='-', marker='o')
    # fig_plot.add_curve(tic_hp_tran, label='(1) TIC->HP',style='--', marker='o')
    fig_plot.save_figure("transcode_quality.png")

def main_plot_ssim(mode="accuracy"):
    fig_plot = RD_Plot("Imagenet", metric="MS_SSIM",
                        anchor=None, fontsize=34,
                        interp='cubic', styles=['-', '--', '-.', ":"])
    # fig_plot.add_curve(jpegai, label='JPEGAI',style='-', marker='o')
    fig_plot.add_curve(bmshj2018, label='ScaleHyperprior (MSE)',style='-', marker='o')
    fig_plot.add_curve(bmshj2018_ssim, label='ScaleHyperprior (SSIM)',style='-', marker='o')
    
    # fig_plot.add_curve(Transcode_JAI_TICsfma, label='Transcode TIC (SFMA)',style='-',marker='o')
    # fig_plot.add_curve(Transcode_JAI_TIC, label='Transcode TIC',style='--', color=colors[3],marker='o')
    # fig_plot.add_curve(TIC, label='TIC',style='-',marker='o')

    # fig_plot.add_curve(hp_tic_tran_retrained, label='(2) HP->TIC (Retrained)',style='-', marker='o')
    # fig_plot.add_curve(hp_tic_tran, label='(1) HP->TIC',style='--', marker='o')

    fig_plot.add_curve(hpssim_tic_tran_adapter_sfma, label='Transcode_HP(SSIM)_TIC',style='-', marker='o')
    fig_plot.add_curve(hpssim_hp_tran_adapter, label='Transcode_HP(SSIM)_HP',style='-', marker='o')
    fig_plot.add_curve(hp_hpssim_tran_adapter, label='Transcode_HP_HP(SSIM)',style='-', marker='o')
    # fig_plot.add_curve(transcode_adapter_v2_quality_TIC_HPssim, label='Transcode_TIC_HP(SSIM)',style='-', marker='o')
    # fig_plot.add_curve(tic_hp_tran, label='(1) TIC->HP',style='--', marker='o')
    fig_plot.save_figure("transcode_quality_ssim.png")

def main_plot_TE_ssim(mode="accuracy"):
    fig_plot = RD_Plot("Imagenet", metric="MS_SSIM_dB",
                        anchor=bmshj2018, fontsize=28,
                        interp='cubic', styles=['-', '--', '-.', ":"])
    fig_plot.add_curve(jpegai_te, label='JPEGAI',style='-', marker='o')
    fig_plot.add_curve(HP_te, label='ScaleHyperprior',style='-', marker='o')
    # fig_plot.add_curve(bmshj2018_ssim, label='ScaleHyperprior_SSIM',style='-', marker='o')
    # fig_plot.add_curve(TIC, label='TIC',style='-',marker='o')

    # fig_plot.add_curve(hp_tic_tran_retrained, label='(2) HP->TIC (Retrained)',style='-', marker='o')
    # fig_plot.add_curve(hp_tic_tran, label='(1) HP->TIC',style='--', marker='o')

    # fig_plot.add_curve(hpssim_tic_tran_adapter_sfma, label='Transcode_HP(SSIM)_TIC',style='-', marker='o')
    # fig_plot.add_curve(tic_hp_tran, label='(1) TIC->HP',style='--', marker='o')
    fig_plot.save_figure("transcode_quality_TE_ssim.png")
    
def zoom_plot(mode="accuracy"):
    fig_plot = RD_Plot("Imagenet", metric="PSNR",
                        anchor=bmshj2018, fontsize=30,
                        interp='cubic', styles=['-', '--', '-.', ":"], legend_out=True, figsize=(13,11))
    fig_plot.add_curve(bmshj2018, label='ScaleHyperprior',style='-', marker='o')
    # fig_plot.add_curve(TIC, label='TIC',style='-',marker='o')

    fig_plot.add_curve(hp_tic_tran_retrained, label='HP->TIC (Retrained Dec)',style='-', marker='o')
    # fig_plot.add_curve(tic_hp_tran_retrained, label='(2) TIC->HP (Retrained)',style='-', marker='o')

    fig_plot.add_curve(hp_tic_tran_adapter, label='HP->TIC (Adapter)',style='--', marker='o')
    # fig_plot.add_curve(tic_hp_tran_adapter_lossA, label='HP->TIC (Adapter, b. Recon of HP)',style='--', marker='o')
    # fig_plot.add_curve(tic_hp_tran_adapter_lossLA, label='HP->TIC (Adapter, c. Latent of TIC)',style='--', marker='o')

    # fig_plot.add_curve(tic_hp_tran_adapter_lossAC, label='HP->TIC (Adapter, ac.)',style='--', marker='o')


    # fig_plot.add_curve(hp_tic_tran_adapter_double, label='HP->TIC (Adapter) (A-1 double)',style='--', marker='o')
    # fig_plot.add_curve(tic_hp_tran_adapter_double_lossA, label='HP->TIC (Adapter double, b. Recon of HP)',style='--', marker='o')
    # fig_plot.add_curve(tic_hp_tran_adapter_double_lossLA, label='HP->TIC (Adapter double, c. Latent of TIC)',style='--', marker='o')

    # fig_plot.add_curve(hp_tic_tran_adapter_skip1, label='HP->TIC (Adapter) (A-2 skip1)',style='--', marker='o')
    # fig_plot.add_curve(transcode_adapter_v1_lossA_TIC_HP, label='TIC->HP (Adapter)',style='--', marker='o', color=dcolors[4])
    fig_plot.add_curve(hp_tic_tran_adapter_sfma, label='HP->TIC (Adapter) (SFMA)',style='--', marker='o', color=dcolors[6])
    # fig_plot.add_curve(transcode_adapter_v2_sfmaA_TIC_HP, label='TIC->HP (Adapter) (SFMA)',style='-', marker='o', color=dcolors[4])
    fig_plot.add_curve(hp_tic_tran_adapter_skip1_sfma, label='HP->TIC (Adapter) (SFMA+skip1)',style='--', marker='o', color=dcolors[7])
    # fig_plot.add_curve(hp_tic_tran_adapter_skipn_sfma, label='HP->TIC (Adapter) (SFMA+skip2)',style='--', marker='o', color=dcolors[8])
    # fig_plot.add_curve(hp_cheng_tran_adapter, label='HP->CHENG (Adapter , a.)',style='--', marker='o')

    fig_plot.save_figure("hptic.png")


def tic_hp_plot(mode="accuracy"):
    fig_plot = RD_Plot("Imagenet", metric="PSNR",
                        anchor=bmshj2018, fontsize=30,
                        interp='cubic', styles=['-', '--', '-.', ":"], legend_out=True, figsize=(13,11))
    # fig_plot.add_curve(bmshj2018, label='ScaleHyperprior',style='-', marker='o')
    fig_plot.add_curve(TIC, label='TIC',style='-',marker='o')

    fig_plot.add_curve(tic_hp_tran_retrained, label='TIC->HP (Retrained Dec)',style='-', marker='o')
    fig_plot.add_curve(transcode_adapter_v1_lossA_TIC_HP, label='TIC->HP (Adapter)',style='--', marker='o')
    fig_plot.add_curve(transcode_adapter_v2_sfmaA_TIC_HP, label='TIC->HP(Adapter) (SFMA)',style='--', marker='o', color=dcolors[6])
    # fig_plot.add_curve(tic_hp_tran_adapter_skip1_sfma, label='TIC->HP (Adapter) (SFMA+skip1)',style='--', marker='o', color=dcolors[7])

    fig_plot.add_curve(transcode_adapter_v1_4m_lossA_TIC_HP, label='TIC->HP (Adapter) (4*)',style='--', marker='o')
    fig_plot.save_figure("tichp.png")


def hp_cheng_plot(mode="accuracy"):
    fig_plot = RD_Plot("Imagenet", metric="PSNR",
                        anchor=bmshj2018, fontsize=30,
                        interp='cubic', styles=['-', '--', '-.', ":"], legend_out=True, figsize=(13,11))
    fig_plot.add_curve(bmshj2018, label='ScaleHyperprior',style='-', marker='o')
    # fig_plot.add_curve(TIC, label='TIC',style='-',marker='o')

    fig_plot.add_curve(hp_cheng_tran_retrain, label='HP->Cheng (Retrained Dec)',style='-', marker='o')
    fig_plot.add_curve(hp_cheng_tran_adapter, label='HP->Cheng (Adapter)',style='--', marker='o')
    fig_plot.add_curve(hp_cheng_tran_adapter_sfma_adapter, label='HP->Cheng (Adapter) (SFMA)',style='--', marker='o', color=dcolors[6])
    fig_plot.add_curve(hp_cheng_tran_adapter_sfma_adapter_skip1, label='HP->Cheng (Adapter) (SFMA+skip1)',style='--', marker='o', color=dcolors[7])

    fig_plot.save_figure("hpcheng.png")

def tic_cheng_plot(mode="accuracy"):
    fig_plot = RD_Plot("Imagenet", metric="PSNR",
                        anchor=bmshj2018, fontsize=30,
                        interp='cubic', styles=['-', '--', '-.', ":"], legend_out=True, figsize=(13,11))
    # fig_plot.add_curve(cheng, label='Cheng2020',style='-',marker='o')
    fig_plot.add_curve(TIC, label='TIC',style='-',marker='o')

    fig_plot.add_curve(tic_cheng_tran_retrain, label='TIC->Cheng (Retrained Dec)',style='-', marker='o')
    fig_plot.add_curve(transcode_adapter_v1_lossA_TIC_CHENG, label='TIC->Cheng (Adapter)',style='--', marker='o')
    fig_plot.add_curve(transcode_adapter_v2_sfmaA_TIC_CHENG, label='TIC->Cheng (Adapter) (SFMA)',style='--', marker='o', color=dcolors[6])
    # fig_plot.add_curve(hp_cheng_tran_adapter_sfma_adapter_skip1, label='TIC->HP (Adapter) (SFMA+skip1)',style='--', marker='o', color=dcolors[7])
    fig_plot.add_curve(transcode_adapter_v1_4m_lossA_TIC_CHENG, label='TIC->Cheng (Adapter) (4*)',style='--', marker='o')

    fig_plot.save_figure("ticcheng.png")

def cheng_hp_plot(mode="accuracy"):
    fig_plot = RD_Plot("Imagenet", metric="PSNR",
                        anchor=bmshj2018, fontsize=30,
                        interp='cubic', styles=['-', '--', '-.', ":"], legend_out=True, figsize=(13,11))
    fig_plot.add_curve(cheng, label='Cheng2020',style='-', marker='o')
    # fig_plot.add_curve(TIC, label='TIC',style='-',marker='o')

    fig_plot.add_curve(cheng_hp_tran_retrain, label='Cheng->HP (Retrained Dec)',style='-', marker='o')
    fig_plot.add_curve(cheng_hp_tran_adapter, label='Cheng->HP (Adapter)',style='--', marker='o')
    fig_plot.add_curve(cheng_hp_tran_adapter_sfma_adapter, label='Cheng->HP (Adapter) (SFMA)',style='--', marker='o', color=dcolors[6])
    # fig_plot.add_curve(cheng_hp_tran_adapter_sfma_adapter_skip1, label='HP->Cheng (Adapter) (SFMA+skip1)',style='--', marker='o', color=dcolors[7])

    fig_plot.save_figure("chenghp.png")

def cheng_tic_plot(mode="accuracy"):
    fig_plot = RD_Plot("Imagenet", metric="PSNR",
                        anchor=bmshj2018, fontsize=30,
                        interp='cubic', styles=['-', '--', '-.', ":"], legend_out=True, figsize=(13,11))
    fig_plot.add_curve(cheng, label='Cheng2020',style='-', marker='o')
    # fig_plot.add_curve(TIC, label='TIC',style='-',marker='o')

    fig_plot.add_curve(cheng_tic_tran_retrain, label='Cheng->TIC (Retrained Dec)',style='-', marker='o')
    fig_plot.add_curve(cheng_tic_tran_adapter, label='Cheng->TIC (Adapter)',style='--', marker='o')
    fig_plot.add_curve(cheng_tic_tran_adapter_sfma_adapter, label='Cheng->TIC (Adapter) (SFMA)',style='--', marker='o', color=dcolors[6])
    # fig_plot.add_curve(cheng_hp_tran_adapter_sfma_adapter_skip1, label='HP->Cheng (Adapter) (SFMA+skip1)',style='--', marker='o', color=dcolors[7])

    fig_plot.save_figure("chengtic.png")
 
def zoomin_plot(mode="accuracy"):
    fig_plot = RD_Plot("Imagenet", metric="PSNR",
                        anchor=bmshj2018, fontsize=30,
                        interp='cubic', styles=['-', '--', '-.', ":"], legend_out=True, xlim=(1.28, 1.58), ylim=(36.8,40.8), figsize=(13,11))
    fig_plot.add_curve(bmshj2018, label='ScaleHyperprior',style='-', marker='o')
    fig_plot.add_curve(TIC, label='TIC',style='-',marker='o')

    fig_plot.add_curve(hp_tic_tran_retrained, label='HP->TIC (Retrained Dec)',style='-', marker='o')
    # fig_plot.add_curve(tic_hp_tran_retrained, label='(2) TIC->HP (Retrained)',style='-', marker='o')

    fig_plot.add_curve(hp_tic_tran_adapter, label='HP->TIC (Adapter)',style='--', marker='o')
    # fig_plot.add_curve(hp_tic_tran_adapter_sfma, label='HP->TIC (Adapter) (SFMA)',style='-', marker='o', color=dcolors[6])
    # fig_plot.add_curve(tic_hp_tran_adapter_lossA, label='HP->TIC (Adapter, b. Recon of HP)',style='--', marker='o')
    # fig_plot.add_curve(tic_hp_tran_adapter_lossLA, label='HP->TIC (Adapter, c. Latent of TIC)',style='--', marker='o')

    # fig_plot.add_curve(tic_hp_tran_adapter_lossAC, label='HP->TIC (Adapter, ac.)',style='--', marker='o')


    # fig_plot.add_curve(hp_tic_tran_adapter_double, label='HP->TIC (Adapter) (A-1 double)',style='--', marker='o')
    # fig_plot.add_curve(tic_hp_tran_adapter_double_lossA, label='HP->TIC (Adapter double, b. Recon of HP)',style='--', marker='o')
    # fig_plot.add_curve(tic_hp_tran_adapter_double_lossLA, label='HP->TIC (Adapter double, c. Latent of TIC)',style='--', marker='o')

    # fig_plot.add_curve(hp_tic_tran_adapter_skip1, label='HP->TIC (Adapter) (A-2 skip1)',style='--', marker='o')
    # fig_plot.add_curve(hp_tic_tran_adapter_sfma, label='HP->TIC (Adapter) (A-3 SFMA)',style='--', marker='o')
    fig_plot.add_curve(hp_tic_tran_adapter_sfma, label='HP->TIC (Adapter) (SFMA)',style='--', marker='o', color=dcolors[6])
    # fig_plot.add_curve(transcode_adapter_v1_lossA_TIC_HP, label='TIC->HP (Adapter)',style='--', marker='o', color=dcolors[4])
    # fig_plot.add_curve(transcode_adapter_v2_sfmaA_TIC_HP, label='TIC->HP (Adapter) (SFMA)',style='-', marker='o', color=dcolors[4])
    fig_plot.add_curve(hp_tic_tran_adapter_skip1_sfma, label='HP->TIC (Adapter) (SFMA+skip1)',style='--', marker='o', color=dcolors[7])
    fig_plot.add_curve(hp_tic_tran_adapter_skipn_sfma, label='HP->TIC (Adapter) (SFMA+skip2)',style='--', marker='o', color=dcolors[8])
    # fig_plot.add_curve(hp_cheng_tran_adapter, label='HP->CHENG (Adapter , a.)',style='--', marker='o')

    fig_plot.save_figure("transcode_adapter_zoom.png")


def store_plot(mode="accuracy"):
    fig_plot = RD_Plot("Imagenet", metric="PSNR",
                        anchor=bmshj2018, fontsize=28,
                        interp='cubic', styles=['-', '--', '-.', ":"])
    # fig_plot.add_curve(bmshj2018, label='ScaleHyperprior',style='-', marker='o')
    # fig_plot.add_curve(TIC, label='TIC',style='-',marker='o')

    # fig_plot.add_curve(hp_tic_tran_retrained, label='HP->TIC (Retrained Dec)',style='-', marker='o')
    # fig_plot.add_curve(hp_tic_tran_retrained, label='(2) TIC->HP (Retrained)',style='-', marker='o')
    colors = plt.rcParams['axes.prop_cycle'].by_key()['color']

    plt.figure(figsize=(14, 8))
    plt.rcParams["font.family"] = "Times New Roman"
    matplotlib.rcParams.update({'font.size': 25})
    lw = 4.5
    ms = 12

    # plt.plot(bmshj2018.bpp[:-2], bmshj2018.PSNR[:-2], label='Original', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[0])
    # plt.plot(twiceenc_test_hp_tic.bpp[:-2], twiceenc_test_hp_tic.PSNR[:-2], label='TwiceEncode HP-TIC', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[5])
    # plt.plot(hp_tic_tran_adapter.bpp[:-2], hp_tic_tran_adapter.PSNR[:-2], label='AdaTrans', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[2])
    plt.plot(hp_tic_tran_adapter.bpp[:-2], hp_tic_tran_adapter.PSNR[:-2], label='AdaTrans', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[2])
    plt.plot(hp_tic_tran_adapter_sfma.bpp[:-2], hp_tic_tran_adapter_sfma.PSNR[:-2], label='AdaTrans (SFMA)', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[1])
    # plt.plot(hp_tic_tran_adapter_encsfma.bpp, hp_tic_tran_adapter_encsfma.PSNR, label='AdaTrans (encSFMA)', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[3])
    # plt.plot(hp_tic_tran_adapter_store.bpp, hp_tic_tran_adapter_store.PSNR, label='AdaTrans (stored, w/o RD-opt)', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[3])
    # plt.plot(hp_tic_tran_adapter_lossC_store.bpp[:-2], hp_tic_tran_adapter_lossC_store.PSNR[:-2], label='AdaTrans (stored, a. loss C)', linestyle='--', marker='o', linewidth=lw, markersize=ms, color=dcolors[2])
    # plt.plot(hp_tic_tran_adapter_sfma_store.bpp, hp_tic_tran_adapter_sfma_store.PSNR, label='AdaTrans (SFMA, stored)', linestyle='--', marker='o', linewidth=lw, markersize=ms, color=dcolors[3])
    # plt.plot(hp_tic_tran_adapter_lossC_store.bpp[:-2], hp_tic_tran_adapter_lossC_store.PSNR[:-2], label='AdaTrans (stored, a. latent loss)', linestyle='--', marker='o', linewidth=lw, markersize=ms, color=dcolors[5])
    plt.plot(hp_tic_tran_adapter_encode_B.bpp, hp_tic_tran_adapter_encode_B.PSNR, label='AdaTrans (stored)', linestyle='--', marker='o', linewidth=lw, markersize=ms, color=dcolors[2])
    plt.plot(hp_tic_tran_adapter_sfma_encode_B.bpp, hp_tic_tran_adapter_sfma_encode_B.PSNR, label='AdaTrans (SFMA, stored)', linestyle='--', marker='o', linewidth=lw, markersize=ms, color=dcolors[1])
    # plt.plot(hp_tic_tran_adapter_encode_A.bpp, hp_tic_tran_adapter_encode_A.PSNR, label='AdaTrans (stored, b. RD-Opt (A))', linestyle='--', marker='o', linewidth=lw, markersize=ms, color=dcolors[4])
    # plt.plot(hp_tic_tran_adapter_sfma_encode_B.bpp, hp_tic_tran_adapter_sfma_encode_B.PSNR, label='AdaTrans (SFMA, stored, b. RD-Opt)', linestyle='--', marker='o', linewidth=lw, markersize=ms, color=dcolors[4])
    # plt.plot(hp_tic_tran_adapter_sfma_encode_joint_B.bpp, hp_tic_tran_adapter_sfma_encode_joint_B.PSNR, label='AdaTrans (SFMA, stored, b. RD-Opt (B) Joint)', linestyle='--', marker='o', linewidth=lw, markersize=ms, color=dcolors[5])
    # plt.plot(hp_tic_tran_adapter_store.bpp, hp_tic_tran_adapter_store.PSNR, label='AdaTrans (Stored)', linestyle='--', marker='o', linewidth=lw, markersize=ms, color=dcolors[2])
    
    # plt.plot(hp_tic_tran_adapter_4x.bpp, hp_tic_tran_adapter_4x.PSNR, label='AdaTrans (4x)', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[5])
    plt.title('(HP, TIC)')
    plt.xlabel('BPP')
    plt.ylabel('PSNR')
    plt.legend()
    plt.grid(True)
    plt.savefig("hptic_store.png", bbox_inches='tight')

def store_plot_2(mode="accuracy"):
    fig_plot = RD_Plot("Imagenet", metric="PSNR",
                        anchor=bmshj2018, fontsize=28,
                        interp='cubic', styles=['-', '--', '-.', ":"])
    # fig_plot.add_curve(bmshj2018, label='ScaleHyperprior',style='-', marker='o')
    # fig_plot.add_curve(TIC, label='TIC',style='-',marker='o')

    # fig_plot.add_curve(hp_tic_tran_retrained, label='HP->TIC (Retrained Dec)',style='-', marker='o')
    # fig_plot.add_curve(hp_tic_tran_retrained, label='(2) TIC->HP (Retrained)',style='-', marker='o')
    colors = plt.rcParams['axes.prop_cycle'].by_key()['color']

    plt.figure(figsize=(14, 8))
    plt.rcParams["font.family"] = "Times New Roman"
    matplotlib.rcParams.update({'font.size': 25})
    lw = 4.5
    ms = 12

    plt.plot(bmshj2018.bpp[:-2], bmshj2018.PSNR[:-2], label='Original', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[0])
    # plt.plot(twiceenc_test_hp_tic.bpp[:-2], twiceenc_test_hp_tic.PSNR[:-2], label='TwiceEncode HP-TIC', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[5])
    # plt.plot(hp_tic_tran_adapter.bpp[:-2], hp_tic_tran_adapter.PSNR[:-2], label='AdaTrans', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[2])
    plt.plot(hp_cheng_tran_adapter.bpp, hp_cheng_tran_adapter.PSNR, label='AdaTrans', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[2])
    plt.plot(hp_cheng_adatrans_store.bpp, hp_cheng_adatrans_store.PSNR, label='AdaTrans (stored)', linestyle='--', marker='o', linewidth=lw, markersize=ms, color=dcolors[2])
    # plt.plot(hp_tic_tran_adapter_encode_B.bpp, hp_tic_tran_adapter_encode_B.PSNR, label='AdaTrans (stored)', linestyle='--', marker='o', linewidth=lw, markersize=ms, color=dcolors[2])
    # plt.plot(hp_tic_tran_adapter_sfma_encode_B.bpp, hp_tic_tran_adapter_sfma_encode_B.PSNR, label='AdaTrans (SFMA, stored)', linestyle='--', marker='o', linewidth=lw, markersize=ms, color=dcolors[1])
    
    plt.title('(HP, Cheng)')
    plt.xlabel('BPP')
    plt.ylabel('PSNR')
    plt.legend()
    plt.grid(True)
    plt.savefig("hpcheng_store.png", bbox_inches='tight')



def jpeg_plot(mode="accuracy"):
    plt.figure(figsize=(15, 8))
    plt.rcParams["font.family"] = "Times New Roman"
    matplotlib.rcParams.update({'font.size': 25})
    lw = 4.5
    ms = 12


    plt.plot(bmshj2018.bpp[:-2], bmshj2018.PSNR[:-2], label='HP', linestyle='--', marker='o', linewidth=lw, markersize=ms, color=dcolors[3])
    # plt.plot(vtm_23_10.bpp, vtm_23_10.PSNR, label='VTM original', linestyle='--', marker='o', linewidth=lw, markersize=ms, color=dcolors[3])
    plt.plot(jpeg.bpp, jpeg.PSNR, label='JPEG original', linestyle='--', marker='o', linewidth=lw, markersize=ms, color=dcolors[0])
    plt.plot(jpeg_tic_tran_adapter_sfma.bpp, jpeg_tic_tran_adapter_sfma.PSNR, label='JPEG->TIC (SFMA)', linestyle='-', marker='o', linewidth=lw, markersize=ms, color="#fd993c")
    plt.plot(jpeg_tic_tran_adapter.bpp, jpeg_tic_tran_adapter.PSNR, label='JPEG->TIC', linestyle='-', marker='o', linewidth=lw, markersize=ms, color="#b36b28")
    plt.plot(jpeg_hp_adatrans_sfma.bpp, jpeg_hp_adatrans_sfma.PSNR, label='JPEG->HP (SFMA)', linestyle='-', marker='o', linewidth=lw, markersize=ms, color="#a6fd3c")
    plt.plot(jpeg_hp_adatrans.bpp, jpeg_hp_adatrans.PSNR, label='JPEG->HP', linestyle='-', marker='o', linewidth=lw, markersize=ms, color="#629720")
    # plt.plot(jpeg_tic_tran_adapter_lw.bpp, jpeg_tic_tran_adapter_lw.PSNR, label='AdaTrans (Light)', linestyle='--', marker='o', linewidth=lw, markersize=ms, color=dcolors[4])
    
    plt.title('JPEG Transcoding')
    plt.xlabel('BPP')
    plt.ylabel('PSNR')
    plt.legend()
    plt.grid(True)
    plt.savefig("jpegtic.png", bbox_inches='tight')

    
def cheng_plot(mode="accuracy"):
    fig_plot = RD_Plot("Imagenet", metric="PSNR",
                        anchor=bmshj2018, fontsize=32,
                        interp='cubic', styles=['-', '--', '-.', ":"], figsize=(17,11), xlim=(0.05,1.05), legend_out=True, ylim = (27.3, 38.2))
    fig_plot.add_curve(bmshj2018, label='ScaleHyperprior',style='-', marker='o')
    fig_plot.add_curve(cheng, label='Cheng2020',style='-',marker='o')
    fig_plot.add_curve(TIC, label='TIC',style='-', marker='o')
    # fig_plot.add_curve(hp_cheng_tran_adapter, label='HP->CHENG (Adapter)',style='--', marker='o')
    # fig_plot.add_curve(hp_cheng_tran_adapter_sfma_adapter_skip1, label='HP->CHENG (Adapter) (SFMA+skip1)',style='--', marker='o')
    # fig_plot.add_curve(hp_tic_tran_adapter_skip1_sfma, label='HP->TIC (Adapter) (SFMA+skip1)',style='--', marker='o')

    fig_plot.add_curve(hp_tic_tran_adapter_sfma, label='HP->TIC (Adapter) (SFMA)',style='--', marker='o')
    fig_plot.add_curve(transcode_adapter_v2_sfmaA_TIC_HP, label='TIC->HP (Adapter) (SFMA)',style='--', marker='o')
    fig_plot.add_curve(hp_cheng_tran_adapter_sfma_adapter, label='HP->CHENG (Adapter) (SFMA)',style='--', marker='o')
    fig_plot.add_curve(transcode_adapter_v2_sfmaA_TIC_CHENG, label='TIC->CHENG (Adapter) (SFMA)',style='--', marker='o')


    fig_plot.save_figure("transcode_adapter_cheng.png")



def paper_subplot():
    plt.figure(figsize=(25,10))
    plt.rcParams["font.family"] = "Times New Roman"
    matplotlib.rcParams.update({'font.size': 32})
    lw =7 
    ms = 15

    ax1 = plt.subplot(1, 4, 1)
    plt.plot(bmshj2018.bpp, bmshj2018.PSNR, label='Original', linestyle='--', marker='o', linewidth=lw, markersize=ms)
    plt.plot(hp_tic_tran_retrained.bpp, hp_tic_tran_retrained.PSNR, label='Retrained', linestyle='-', marker='o', linewidth=lw, markersize=ms)
    plt.plot(hp_tic_tran_adapter.bpp, hp_tic_tran_adapter.PSNR, label='AdaTrans', linestyle='-', marker='o', linewidth=lw, markersize=ms)
    plt.plot(hp_tic_tran_adapter_sfma.bpp, hp_tic_tran_adapter_sfma.PSNR, label='AdaTrans (SFMA)', linestyle='-', marker='o', linewidth=lw, markersize=ms)
    plt.plot(hp_tic_tran_adapter_skip1_sfma.bpp, hp_tic_tran_adapter_skip1_sfma.PSNR, label='AdaTrans (SFMA+DLR)', linestyle='-', marker='o', linewidth=lw, markersize=ms)
    plt.title('(HP, TIC)')
    plt.xlabel('BPP')
    plt.ylabel('PSNR')
    plt.grid()

    
    plt.subplot(1, 4, 2, sharey = ax1)
    plt.plot(TIC.bpp, TIC.PSNR, label='Original', linestyle='--', marker='o', linewidth=lw, markersize=ms)
    plt.plot(tic_hp_tran_retrained.bpp, tic_hp_tran_retrained.PSNR, label='Retrained', linestyle='-', marker='o', linewidth=lw, markersize=ms)
    plt.plot(transcode_adapter_v1_lossA_TIC_HP.bpp, transcode_adapter_v1_lossA_TIC_HP.PSNR, label='AdaTrans', linestyle='-', marker='o', linewidth=lw, markersize=ms)
    plt.plot(transcode_adapter_v2_sfmaA_TIC_HP.bpp, transcode_adapter_v2_sfmaA_TIC_HP.PSNR, label='AdaTrans (SFMA)', linestyle='-', marker='o', linewidth=lw, markersize=ms)
    # plt.plot(hp_tic_tran_adapter_skip1_sfma.bpp, hp_tic_tran_adapter_skip1_sfma.PSNR, label='AdaTrans (SFMA+DLR)', linestyle='-', marker='o', linewidth=lw, markersize=ms)
    plt.title('(TIC, HP)')
    plt.xlabel('BPP')
    plt.grid()

    plt.subplot(1, 4, 3, sharey = ax1)
    plt.plot(bmshj2018.bpp, bmshj2018.PSNR, label='Original', linestyle='--', marker='o', linewidth=lw, markersize=ms)
    plt.plot(hp_cheng_tran_retrain.bpp, hp_cheng_tran_retrain.PSNR, label='Retrained', linestyle='-', marker='o', linewidth=lw, markersize=ms)
    plt.plot(hp_cheng_tran_adapter.bpp, hp_cheng_tran_adapter.PSNR, label='AdaTrans', linestyle='-', marker='o', linewidth=lw, markersize=ms)
    plt.plot(hp_cheng_tran_adapter_sfma_adapter.bpp, hp_cheng_tran_adapter_sfma_adapter.PSNR, label='AdaTrans (SFMA)', linestyle='-', marker='o', linewidth=lw, markersize=ms)
    plt.plot(hp_cheng_tran_adapter_sfma_adapter_skip1.bpp, hp_cheng_tran_adapter_sfma_adapter_skip1.PSNR, label='AdaTrans (SFMA+DLR)', linestyle='-', marker='o', linewidth=lw, markersize=ms)
    plt.title('(HP, Cheng)')
    plt.xlabel('BPP')
    plt.grid()

    plt.legend(loc='center left', bbox_to_anchor=(-2.35, -0.22), fancybox=True, shadow=True, ncol=3)

    plt.subplot(1, 4, 4, sharey = ax1)
    plt.plot(TIC.bpp, TIC.PSNR, label='Original', linestyle='--', marker='o', linewidth=lw, markersize=ms)
    plt.plot(tic_cheng_tran_retrain.bpp, tic_cheng_tran_retrain.PSNR, label='Retrained', linestyle='-', marker='o', linewidth=lw, markersize=ms)
    plt.plot(transcode_adapter_v1_lossA_TIC_CHENG.bpp, transcode_adapter_v1_lossA_TIC_CHENG.PSNR, label='AdaTrans', linestyle='-', marker='o', linewidth=lw, markersize=ms)
    plt.plot(transcode_adapter_v2_sfmaA_TIC_CHENG.bpp, transcode_adapter_v2_sfmaA_TIC_CHENG.PSNR, label='AdaTrans (SFMA)', linestyle='-', marker='o', linewidth=lw, markersize=ms)
    # plt.plot(hp_tic_tran_adapter_skip1_sfma.bpp, hp_tic_tran_adapter_skip1_sfma.PSNR, label='AdaTrans (SFMA+DLR)', linestyle='-', marker='o' linewidth=lw, markersize=ms)
    plt.title('(TIC, Cheng)')
    plt.xlabel('BPP')
    plt.grid()
    # plt.legend()

    plt.savefig("paper_subplot.png", bbox_inches='tight')


def paper_subplot_6():
    plt.figure(figsize=(25,9))
    plt.rcParams["font.family"] = "Times New Roman"
    matplotlib.rcParams.update({'font.size': 25})
    lw = 4.5
    ms = 12

    ax1 = plt.subplot(1, 4, 1)
    plt.plot(bmshj2018.bpp[:-2], bmshj2018.PSNR[:-2], label='Original', linestyle='--', marker='o', linewidth=lw, markersize=ms, color=dcolors[0])
    plt.plot(hp_tic_tran_retrained.bpp[:-2], hp_tic_tran_retrained.PSNR[:-2], label='Re-training', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[1])
    plt.plot(hp_tic_tran_adapter.bpp[:-2], hp_tic_tran_adapter.PSNR[:-2], label='AdaTrans', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[2])
    plt.plot(hp_tic_tran_adapter_sfma.bpp[:-2], hp_tic_tran_adapter_sfma.PSNR[:-2], label='AdaTrans (SFMA)', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[3])
    plt.plot(hp_tic_tran_adapter_skip1_sfma.bpp[:-2], hp_tic_tran_adapter_skip1_sfma.PSNR[:-2], label='AdaTrans (SFMA+DLR)', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[4])
    # plt.plot(hp_tic_tran_adapter_4x.bpp, hp_tic_tran_adapter_4x.PSNR, label='AdaTrans (4x)', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[5])
    plt.title('(HP, TIC)')
    plt.xlabel('BPP')
    plt.ylabel('PSNR')
    plt.grid()

    plt.legend(loc='center left', bbox_to_anchor=(0.1, -0.175), fancybox=True, shadow=True, ncol=5)

    
    plt.subplot(1, 4, 2, sharey = ax1)
    plt.plot(TIC.bpp[:-2], TIC.PSNR[:-2], label='Original', linestyle='--', marker='o', linewidth=lw, markersize=ms, color=dcolors[0])
    plt.plot(tic_hp_tran_retrained.bpp[:-2], tic_hp_tran_retrained.PSNR[:-2], label='Retrained', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[1])
    plt.plot(transcode_adapter_v1_lossA_TIC_HP.bpp[:-2], transcode_adapter_v1_lossA_TIC_HP.PSNR[:-2], label='AdaTrans', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[2])
    plt.plot(transcode_adapter_v2_sfmaA_TIC_HP.bpp, transcode_adapter_v2_sfmaA_TIC_HP.PSNR, label='AdaTrans (SFMA)', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[3])
    # plt.plot(hp_tic_tran_adapter_skip1_sfma.bpp, hp_tic_tran_adapter_skip1_sfma.PSNR, label='AdaTrans (SFMA+DLR)', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[4])
    plt.title('(TIC, HP)')
    plt.xlabel('BPP')
    plt.grid()

    plt.subplot(1, 4, 3, sharey = ax1)
    plt.plot(bmshj2018.bpp[:-2], bmshj2018.PSNR[:-2], label='Original', linestyle='--', marker='o', linewidth=lw, markersize=ms, color=dcolors[0])
    plt.plot(hp_cheng_tran_retrain.bpp, hp_cheng_tran_retrain.PSNR, label='Retrained', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[1])
    plt.plot(hp_cheng_tran_adapter.bpp, hp_cheng_tran_adapter.PSNR, label='AdaTrans', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[2])
    plt.plot(hp_cheng_tran_adapter_sfma_adapter.bpp, hp_cheng_tran_adapter_sfma_adapter.PSNR, label='AdaTrans (SFMA)', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[3])
    plt.plot(hp_cheng_tran_adapter_sfma_adapter_skip1.bpp, hp_cheng_tran_adapter_sfma_adapter_skip1.PSNR, label='AdaTrans (SFMA+DLR)', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[4])
    plt.title('(HP, Cheng)')
    plt.xlabel('BPP')
    plt.grid()


    plt.subplot(1, 4, 4, sharey = ax1)
    plt.plot(TIC.bpp[:-2], TIC.PSNR[:-2], label='Original', linestyle='--', marker='o', linewidth=lw, markersize=ms, color=dcolors[0])
    plt.plot(tic_cheng_tran_retrain.bpp, tic_cheng_tran_retrain.PSNR, label='Retrained', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[1])
    plt.plot(transcode_adapter_v1_lossA_TIC_CHENG.bpp, transcode_adapter_v1_lossA_TIC_CHENG.PSNR, label='AdaTrans', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[2])
    plt.plot(transcode_adapter_v2_sfmaA_TIC_CHENG.bpp, transcode_adapter_v2_sfmaA_TIC_CHENG.PSNR, label='AdaTrans (SFMA)', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[3])
    plt.plot(transcode_adapter_v2_1m_SFMA_skip_TIC_CHENG.bpp, transcode_adapter_v2_1m_SFMA_skip_TIC_CHENG.PSNR, label='AdaTrans (SFMA+DLR)', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[4])
    plt.title('(TIC, Cheng)')
    plt.xlabel('BPP')
    plt.grid()
    # plt.legend()

    plt.savefig("paper_subplot_6.png", bbox_inches='tight')



def paper_subplot_ablation():
    plt.figure(figsize=(13,7))
    plt.rcParams["font.family"] = "Times New Roman"
    matplotlib.rcParams.update({'font.size': 23})
    lw = 4.5
    ms = 12

    # ax1 = plt.subplot(1, 2, 1)
    # plt.plot(transcode_adapter_v1_lossA_TIC_HP.bpp[:-2], transcode_adapter_v1_lossA_TIC_HP.PSNR[:-2], label='AdaTrans', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[2])
    # plt.plot(transcode_adapter_v1_4m_lossA_TIC_HP.bpp[:-2], transcode_adapter_v1_4m_lossA_TIC_HP.PSNR[:-2], label='AdaTrans (4x)', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[5])
    # plt.plot(transcode_adapter_v2_sfmaA_TIC_HP.bpp, transcode_adapter_v2_sfmaA_TIC_HP.PSNR, label='AdaTrans (SFMA)', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[3])
    # plt.title('(TIC, HP)')
    # plt.xlabel('BPP')
    # plt.ylabel('PSNR')
    # plt.grid()
    # plt.legend(loc='center left', bbox_to_anchor=(-0.27, -0.185), fancybox=True, shadow=True, ncol=3)

    ax1 = plt.subplot(1, 2, 1)
    # plt.plot(hp_tic_tran_retrained.bpp[:-2], hp_tic_tran_retrained.PSNR[:-2], label='Re-training', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[1])
    plt.plot(hp_tic_tran_adapter.bpp[:-2], hp_tic_tran_adapter.PSNR[:-2], label='AdaTrans', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[2])
    plt.plot(hp_tic_tran_adapter_sfma.bpp[:-2], hp_tic_tran_adapter_sfma.PSNR[:-2], label='AdaTrans (SFMA)', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[3])
    # plt.plot(hp_tic_tran_adapter_skip1_sfma.bpp[:-2], hp_tic_tran_adapter_skip1_sfma.PSNR[:-2], label='AdaTrans (SFMA+DLR)', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[4])
    plt.plot(hp_tic_tran_adapter_4x.bpp, hp_tic_tran_adapter_4x.PSNR, label='AdaTrans (4x)', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[5])
    plt.title('(HP, TIC)')
    plt.xlabel('BPP')
    plt.ylabel('PSNR')
    plt.grid()
    plt.legend(loc='center left', bbox_to_anchor=(0, -0.185), fancybox=True, shadow=True, ncol=3)

    plt.subplot(1, 2, 2, sharey = ax1)
    # plt.plot(TIC.bpp[:-2], TIC.PSNR[:-2], label='Original', linestyle='--', marker='o', linewidth=lw, markersize=ms, color=dcolors[0])
    # plt.plot(tic_cheng_tran_retrain.bpp, tic_cheng_tran_retrain.PSNR, label='Retrained', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[1])
    plt.plot(transcode_adapter_v1_lossA_TIC_CHENG.bpp, transcode_adapter_v1_lossA_TIC_CHENG.PSNR, label='AdaTrans', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[2])
    plt.plot(transcode_adapter_v1_4m_lossA_TIC_CHENG.bpp, transcode_adapter_v1_4m_lossA_TIC_CHENG.PSNR, label='AdaTrans (4x)', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[5])
    plt.plot(transcode_adapter_v2_sfmaA_TIC_CHENG.bpp, transcode_adapter_v2_sfmaA_TIC_CHENG.PSNR, label='AdaTrans (SFMA)', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[3])
    # plt.plot(transcode_adapter_v2_1m_SFMA_skip_TIC_CHENG.bpp, transcode_adapter_v2_1m_SFMA_skip_TIC_CHENG.PSNR, label='AdaTrans (SFMA+DLR)', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[4])
    plt.title('(TIC, Cheng)')
    plt.xlabel('BPP')
    plt.grid()
    # plt.legend()

    plt.savefig("paper_subplot_ablation.png", bbox_inches='tight')



if __name__=='__main__':
    # main_plot()
    # main_plot_ssim()

    # for i in range(1,7):
    #     jpegaieval_plot(i)

    jpegai_subplot()
    jpegai_hp_subplot()
    # jpegai_rd(1)
    # jpegai_rd(6)
    # jpegai_rd(7)
    # jpegai_rd(8)

    # main_plot_TE_ssim()
    # paper_subplot()
    # paper_subplot_6()
    # paper_subplot_ablation()

    # zoom_plot()
    # tic_hp_plot()
    # hp_cheng_plot()
    # tic_cheng_plot()
    # cheng_hp_plot()
    # cheng_tic_plot()

    # jpeg_plot()



    # cheng_plot()
    # zoomin_plot()
    # store_plot()
    # store_plot_2()