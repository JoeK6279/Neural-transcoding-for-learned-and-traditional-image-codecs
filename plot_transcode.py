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


class RD_Curve:
    def __init__(self, data=None, index=['bpp', 'PSNR', 'bpp_store']):
        assert len(index) != 0
        assert any('PSNR' in s for s in index)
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
    def PSNR(self):
        return self.get_series('PSNR')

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


def BD_RATE(R1, PSNR1, R2, PSNR2, piecewise=0, lower_bound=0):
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


def BD_PSNR(R1, PSNR1, R2, PSNR2, piecewise=0):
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
        self.fontsize = fontsize
        matplotlib.rcParams.update({'font.size': fontsize})
        self.buffer = plt.figure(figsize=figsize, num="buf")
        self.bx = self.buffer.add_subplot(111)
        self.fig = plt.figure(figsize=figsize, num="R_D")

        self.curves = []
        self.colors = colors if colors != "default" else plt.rcParams['axes.prop_cycle'].by_key()[
            'color']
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
        else:
            plt.ylabel("PSNR (dB)", fontsize=32)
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
            leg = self.ax.legend(handles, labels, loc='best', prop={'size': self.fontsize}, ncol=2 if twocols else 1, columnspacing=-2.7, handlelength=2.5)
        else:
            leg = self.ax.legend(handles, labels,loc='center left', bbox_to_anchor=(1, 0.5), fancybox=True, shadow=True, ncol=1)
            # leg = self.ax.legend(handles, labels,loc='upper center', bbox_to_anchor=(0.5, -0.05),fancybox=True, shadow=True, ncol=4)
        return leg

    def plot(self):
        for c in self.curves:
            pass
        self.add_legend()
        plt.show()

    def save_figure(self, filename, plot_upperbound=None, right_align=False, twocolumn_legend=None, gen=False, xlog=False):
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

        if xlog:
            plt.figure('buf')
            plt.xscale('log')
            plt.figure('R_D')
            plt.xscale('log')
        # print(plt.gca().get_xlim(), plt.gca().get_ylim())
        plt.savefig(filename,bbox_inches='tight')
        plt.close(self.fig)
        plt.close(self.buffer)

	

bmshj2018 = RD_Curve([
[0.131123, 27.5817, None],
[0.208698, 29.197, None],
[0.319482, 30.9716, None],
[0.477692, 32.8391, None],
[0.667178, 34.5263, None],
[0.937224, 36.743, None],
# [1.25658, 38.5829, None],
# [1.65633, 40.5563, None],
])

TIC = RD_Curve([
[0.126473, 28.3712, 0.923719],
[0.196647, 29.8196, 0.94636],
[0.29853,  31.4325, 0.963722],
[0.442259, 33.187,  0.975876],
[0.643021, 35.1133, 0.983767],
[0.919902, 37.0809, 0.989049],
# [1.24383, 39.0473, None],
# [1.63141, 40.9644, None],
])


################ HP->TIC ################

hp_tic_tran = RD_Curve([
[0.131123,11.2313, None],
[0.208698,11.3568, None],
[0.319482,11.2394, None],
[0.477692,11.226, None],
[0.937224, 11.4036, None],
# [1.25658, 11.3046, None],
# [1.65633, 11.0815, None],
])

hp_tic_tran_retrained = RD_Curve([
[0.131123, 27.7085, None],
[0.208697, 29.2045, None],
[0.319482, 31.0568, None],
[0.477692, 33.0215, None],
[0.937224, 36.798, None],
# [1.25658, 38.3973, None],
# [1.65633, 40.3187, None],
])


hp_tic_tran_adapter = RD_Curve([ #loss A
[0.131122,27.4234, 2.92179],
[0.208697, 29.0226, 2.68751],
[0.319482, 30.4043, 3.46752],
# [0.477692, 31.4062, 3.96212],
[0.477692, 31.7358, None], #re
# [0.667176, 34.1877, None],
[0.667176, 34.0106, None], #re
[0.937224, 35.4833, 7.57006],
# [1.25657, 36.6733, 4.01651],
# [1.65633,38.6095, 4.19034],
])


hp_tic_tran_adapter_store = RD_Curve([
# [2.44995, 26.7794, None],
# [1.71948, 28.3255, None],
# [2.27591, 29.8103, None],
# [2.25283, 31.1578, None],
# [3.88172, 34.5057, None],

[2.92177, 26.8554, None],
[2.68748, 28.3755, None],
[3.46743, 29.7944, None],
[4.55244, 31.1479, None],
[4.82351, 33.0534, None],
[4.55927, 34.5105, None],
])

hp_tic_tran_adapter_encode_B = RD_Curve([
[0.107666, 26.6172, None],
[0.170645,27.917, None],
[0.26627, 29.226, None],
[0.398722,30.5463, None],
[0.580803, 32.853, None],
[0.922675,34.2267, None],
])


hp_tic_tran_adapter_encode_A = RD_Curve([
[0.71494, 26.9462, None],
[2.97082, 33.6146, None]
])


hp_tic_tran_adapter_lossB = RD_Curve([
[0.131122,27.0911, 4.32059],
[0.208697, 28.164, 6.55138],
[0.319482, 29.9138, 4.95672],
[0.477692, 31.2088, 5.84247],
[0.937224, 34.9494, 5.2476],
[1.25657, 36.3122, 4.50695],
[1.65633, 38.4565, 4.50265],
])

hp_tic_tran_adapter_lossC = RD_Curve([
[0.131122,26.4771, 0.125932],
[0.208697, 28.5218, 0.188336],
[0.319482, 29.4082, 0.382145],
[0.477692, 30.7046, 0.464852],
[0.937224, 34.7063, 1.26868],
[1.25657, 36.083, 1.77885],
[1.65633,  38.1082, 2.30408],
])

hp_tic_tran_adapter_lossC_store = RD_Curve([
[0.125932, 26.2022, None],
[0.188336, 27.72, None],
[0.382145, 28.9093, None],
[0.464852, 30.2237, None],
[1.26868, 33.9462, None],
[1.77885, 35.3016, None],
[2.30408, 37.2632, None],
])

hp_tic_tran_adapter_double = RD_Curve([
[1.65633,38.5116, None],
[0.937224, 35.8162, None],
[0.477692, 32.1241, None],
])

hp_tic_tran_adapter_double_lossB = RD_Curve([
[1.65633,38.3921, None],
[0.937224, 35.5223, None],
[0.477692, 31.5192, None],
])

hp_tic_tran_adapter_double_lossC = RD_Curve([
[1.65633,38.1583, None],
[0.937225, 34.6936, None],
[0.477692, 30.8648, None],
])

		
hp_tic_tran_adapter_lossAC = RD_Curve([
[0.131123, 27.1671, 0.179127],
[0.208698, 28.7296, 0.262993],
[0.477692, 31.434, 0.57789],
[1.6563342809677124, 37.74811935424805, 2.839869976043701]
])


hp_tic_tran_adapter_sfma = RD_Curve([
[0.131123, 27.6199, None], #1
[0.208698, 29.2822, None], #2
[0.319482, 31.057, None],
[0.477692, 32.401, None],  #4
[0.667178, 34.7008, None],
[0.937224, 36.1689, None],  #6
# [1.25657, 38.1679, None], #7 re
# [1.65633, 39.6346, None],  #8
])

hp_tic_tran_adapter_sfma_encode_B = RD_Curve([
[0.112252, 26.9224, None],
[0.17923, 28.4388, None],
[0.272927, 29.6179, None],
[0.408102, 31.0094, None],
[0.589056, 33.2602, None],
[0.86563, 34.554 , None],
])	

hp_tic_tran_adapter_sfma_encode_B_joint = RD_Curve([
[0.109742, 26.7026, None],
[0.165673, 28.1552, None],
[0.264715, 29.2785, None],
[0.383443, 30.7894, None],
[0.580941, 32.8738, None],
[0.856833, 34.4628, None],
])

hp_tic_tran_adapter_skip1 = RD_Curve([
[0.131122, 26.8713, None],
[0.208697, 28.6473, None],
[0.319482, 29.792, None],
[0.477692, 32.1401, None],
[0.667176, 34.6976, None],
[0.937225, 35.7461, None],
[1.25657, 37.091, None],
[1.65633, 38.4211, None],
])

hp_tic_tran_adapter_skip1_sfma = RD_Curve([
[0.131122, 27.6626, None],
[0.208697, 29.0753, None],
[0.319482, 31.0489, None],
[0.477692, 32.897, None], #5e-4
[0.667176, 34.6976, None],
[0.937224, 36.5356, None], #5e-4
[1.25657, 37.6784, None],
[1.65633, 39.2585, None], #5e-4
])


hp_tic_tran_adapter_skipn_sfma = RD_Curve([
[0.208697, 29.3062, None],
[0.477692, 32.9597, None],
[0.937224, 36.5523, None],
[1.65633, 39.8117, None],
])


hp_tic_tran_adapter_4x = RD_Curve([
[0.131123, 27.0714, None],
[0.208698, 28.8737, None],
[0.319482, 30.2587, None],
[0.477692, 32.047, None],
[0.667176, 34.3005, None],
[0.937224, 36.1076, None],
])

hp_tic_tran_adapter_encsfma = RD_Curve([
[0.119309, 26.4332, None],
# [0.118667, 25.9401, None],
[0.186877, 28.5229, None],
[0.280461, 29.8117, None],
# [0.280027, 29.296, None],
# [0.281422, 28.85, None],
[0.410893, 31.8069, None],
# [0.623639, 33.572, None],	
[0.621971, 33.993, None],
[0.869076, 35.9323, None],
])


transcode_2enc_HP_TIC = RD_Curve([
[0.131123,  26.4184, None], # 0.0883693,
[0.208698, 27.8665, None], # 0.142328, 
[0.319482, 29.408, None], # 0.225729, 
[0.477692, 31.1015, None], # 0.352699, 
[0.667178, 32.8107, None], # 0.533829, 
[0.937224, 34.7868, None], # 0.800885, 
])


################ TIC->HP ################

tic_hp_tran = RD_Curve([
[0.126473, 12.0527,None],
[0.196647, 8.8494 ,None],
[0.29853 , 10.2047,None],
[0.442259, 9.11614,None],
[0.919902, 9.04405,None],
# [1.24383 , 9.2718 ,None],
# [1.6314  , 9.81349,None],
])


tic_hp_tran_retrained = RD_Curve([
[0.126473, 27.54, None],
[0.196647, 28.77, None],
[0.29853, 30.20, None],
[0.442259, 31.69, None],
[0.643028, 33.8479, None],
[0.9199, 36.08, None],
# [1.2438, 37.95, None],
# [1.6314, 39.50, None],
]) # 1,2,3,4,6,7,8

transcode_adapter_v1_lossA_TIC_HP = RD_Curve([
[0.126473, 27.42, None],
[0.196647, 28.58, None],
[0.29853, 29.76, None],
[0.442259, 30.84, None],
[0.643025, 32.80, None],
[0.919902, 33.91, None],
# [1.24383, 35.07, None],
# [1.63141, 35.10, None],
]) # 1,2,3,4,6,7,8


transcode_adapter_v2_sfmaA_TIC_HP = RD_Curve([
[0.126473, 27.64, None],
[0.196647, 28.89, None],
[0.29853, 30.20, None],
[0.442259, 31.59, None],
[0.643025, 34.10, None],
[0.919902, 35.29, None]]) # 1,2,3,4,6

transcode_adapter_v2_sfmaC_TIC_HP = RD_Curve([
[0.126473, 11.32,None],
[0.196647, 12.65,None],
[0.29853, 15.08,None],
[0.442259, 13.67,None],
[0.919902, 10.85,None],
# [1.24383, 9.06,None],
# [1.63141, 10.08,None] 
] ) # 1,2,3,4,6,7,8

transcode_adapter_v1_4m_lossA_TIC_HP = RD_Curve([
[0.126473, 27.60, None],
[0.196647, 29.19, None],
[0.29853, 30.34, None],
[0.442259, 31.59, None],
[0.643025, 33.68, None],
[0.919902, 34.82, None],
# [1.24383, 36.30, None],
# [1.63141, 37.90, None]
]) # 1,2,3,4,6,7,8

tic_hp_tran_encsfma= RD_Curve([
[ 0.120628,27.8101, None],
[ 0.193834,29.2309, None],
[ 0.300082,30.7653, None],
[ 0.451571,32.2647, None],
[ 0.64408, 34.3004,None],
[ 0.900292,35.9857, None]
])

# tic_hp_tran_adapter_store = RD_Curve([
# ])

tic_hp_tran_adapter_encode_B = RD_Curve([
[0.11669, 26.2537, None],
[0.178943, 27.4432, None],
[0.270611, 28.8082, None],
[0.409257, 30.3617, None],
[0.592007, 32.4203, None],
[0.867156, 34.1945, None],
])

transcode_2enc_TIC_HP = RD_Curve([
[0.126473,26.4613, None], # 0.10935, 
[0.196647, 27.8978, None], # 0.172911,
[0.29853,  29.4277, None], # 0.260583,
[0.442259, 31.0925, None], # 0.397319,
[0.643028, 32.7289, None], # 0.569134,
[0.9199,  34.691, None], # 0.812666,
])

########## HP-CHENG ###############

cheng = RD_Curve([
[0.114176, 28.4654, None],
[0.172882, 29.7945, None],
[0.267543, 31.3507, None],
[0.424778, 33.4317, None],
[0.593195, 35.0231, None],
[0.804066, 36.676, None],
])

hp_cheng_tran_retrain = RD_Curve([
# [0.131122, 27.3646, None],
# [0.208697, 28.771, None],
# [0.319482, 30.0243, None],
# [0.477692, 32.4525, None],
# [0.667176, 33.6564, None],
# [0.937224, 33.7201, None],

# [0.131122, 27.3097, None],
# [0.208697, 28.6956, None],
# [0.319482, 29.8598, None],
# [0.477692, 32.8017, None],
# [0.667176, 34.3228, None],

#CONV
[0.131122, 27.3935, None],
[0.208697, 28.8771, None],
[0.319482, 30.8816, None], 
[0.477692, 32.5617, None],
[0.667176, 34.6203, None], 
[0.937225, 36.1253, None],
])

hp_cheng_tran_adapter = RD_Curve([
[0.131122, 27.5136, None],
[0.208697, 28.8887, None],
[0.319482, 30.0191, None],
[0.477692, 31.7187, None], #re
[0.667176, 32.9036, None], #re
[0.937224, 34.3377, None], #re
])

# TODO load 5
hp_cheng_tran_adapter_sfma_adapter = RD_Curve([
# [0.208697, 29.1278, None],
# [0.319482, 30.8519, None],
# [0.937224, 35.9186, None],
[0.131122, 27.4628, None],  #re
[0.208697, 29.2349, None],  #re
[0.319482, 30.8145, None],  #re
[0.477692, 32.8221, None],  #re, load
[0.667176, 34.3137, None],  #load
[0.937224, 35.8798, None],  #re
])


hp_cheng_tran_adapter_sfma_adapter_skip1 = RD_Curve([
[0.131123, 26.9056, None],
[0.208697, 29.2597, None],
[0.319482, 30.8207, None],
[0.477692, 32.6464, None], #load sfma re
[0.667178, 34.0104, None], #load sfma re
[0.937224, 35.9979, None],
])



hp_cheng_adatrans_store = RD_Curve([
[0.1311, 26.53, None],
[0.2087, 27.78, None],
[0.3195, 28.88, None],
[0.4777, 30.54, None],
[0.6672, 32.14, None],
[0.9373, 33.52, None],
])

transcode_2enc_HP_CHENG = RD_Curve([
[0.131122, 26.5536, None], #0.0775051,
[0.208697,  27.9273, None], #0.125274, 
[0.319482,  29.4838, None], #0.20663,  
[0.477692,  31.2478, None], #0.335411, 
[0.667176,  32.8889, None], #0.495901, 
[0.937224,  34.7957, None], #0.710666, 
])


hp_cheng_adatrans_encsfma = RD_Curve([
[0.123405, 26.6699, None],
[0.194764, 28.7438, None],
[0.282939, 30.1434, None],
[0.433154, 31.9525, None],
[0.613165, 33.5253, None],
[0.814138, 35.0115, None],
])


########## TIC_CHENG #############

tic_cheng_tran_retrain = RD_Curve([
# [0.126473, 27.2982, None],
# [0.196654, 28.6734, None],
# [0.298527, 29.2954, None],
# [0.442253, 32.6702, None],
# [0.643025, 31.8002, None],
# [0.9199, 32.9501, None],

#CONV
# [0.196654, 28.9919, None],
[0.196654, 29.5149, None],
[0.29853, 31.0202, None],
[0.442253, 32.8662, None],
[0.643028, 34.6654, None],
[0.919901, 36.1221, None],
])



transcode_adapter_v1_lossA_TIC_CHENG = RD_Curve([
[0.126473, 27.66, None],
[0.196647, 28.86, None],
[0.29853, 30.16, None],
[0.442259, 31.60, None],
[0.643025, 33.35, None],
[0.919902, 34.65, None]]) # 1,2,3,4,6


transcode_adapter_v2_sfmaA_TIC_CHENG = RD_Curve([
[0.126473, 28.09, None],
[0.196647, 29.45, None],
[0.29853, 30.83, None],
[0.442259, 32.50, None],
[0.643025, 34.97, None],
[0.919902, 36.08, None]]) # 1,2,3,4,6

transcode_adapter_v2_sfmaC_TIC_CHENG = RD_Curve([
[0.126473, 24.08, None],
[0.196647, 24.73, None],
[0.29853, 27.03, None],
[0.442259, 29.15, None],
[0.919902, 31.14, None]]) # 1,2,3,4,6


transcode_adapter_v1_4m_lossA_TIC_CHENG = RD_Curve([
[0.126473, 27.89, None],
[0.196647, 28.98, None],
[0.29853, 30.33, None],
[0.442259, 32.16, None],
[0.643025, 33.99, None],
[0.919902, 34.99, None]]) # 1,2,3,4,6


transcode_adapter_v2_1m_SFMA_skip_TIC_CHENG = RD_Curve([
[0.126473, 27.71, None],
[0.196647, 28.95, None],
[0.29853, 30.31, None],
[0.442259, 32.00, None],
[0.6403, 34.01, None],
[0.919902, 34.95, None]]) # 1,2,3,4,5,6


transcode_2enc_TIC_CHENG = RD_Curve([
[0.126473,  26.9496, None], #0.0861699
[0.196647,28.2391, None], #0.135614,
[0.29853, 29.6481, None], #0.214375,
[0.442259, 31.418, None], #0.34591, 
[0.643025,33.0341, None], #0.499361,
[0.919902,34.8274, None], #0.708485,
])

tic_cheng_adatrans_encsfma = RD_Curve([ 
[0.122491, 28.2351, None],
[0.189904, 29.5266, None],
[0.275523, 30.7962, None],
[0.441026, 32.6185, None],
[0.606895, 34.3801, None],
[0.825692, 35.7379, None],
])

############# Cheng->HP ##############

cheng_hp_tran_adapter = RD_Curve([
[0.172886, 28.2966, None],
[0.267537, 29.1354, None],
[0.42476, 29.4007, None],
[0.593174, 30.1708, None]
])


cheng_hp_tran_retrain = RD_Curve([
[0.42476, 31.9584, None],
[0.593174, 33.1121, None],
])


	
cheng_hp_tran_adapter_sfma_adapter = RD_Curve([
[0.114164, 27.5092, None],
[0.267537, 29.7739, None],
[0.593174, 29.9307, None],
])


############ Cheng->TIC ##############

cheng_tic_tran_retrain = RD_Curve([
[0.424778, 33.3117, None],
])

cheng_tic_tran_adapter = RD_Curve([
[0.114176, 28.0565, None],
[0.172882, 29.2329, None],
[0.267543, 30.5918, None],
[0.424778, 32.5579, None],
[0.804066, 35.1462, None],
])


cheng_tic_tran_adapter_sfma_adapter = RD_Curve([
[0.114164, 28.2165, None],
[0.267537, 30.951, None],
[0.593174, 34.7325, None],
[0.804086, 35.9229, None],
])


#########################################
############# JPEG -> TIC ################
#########################################



jpeg = RD_Curve([
[0.3266, 26.672, None], #10
[0.5083, 29.145, None], #20
[0.6598, 30.491, None], #30
[0.7856, 31.422, None], #40
[0.9055, 32.174, None], #50
[1.0366, 32.908, None], #60
])

jpeg_tic_tran_adapter_sfma = RD_Curve([
[0.326589, 28.46, None],
[0.508269,  30.8344,  None],
[0.659793, 31.864, None],
[0.785572,  32.7964 ,  None],
[0.905521, 33.7054, None],
[1.03659, 34.1762, None],
])  


jpeg_tic_tran_adapter = RD_Curve([
[0.326589, 28.0361, None],
[0.508269, 30.222, None],
[0.659793, 30.88, None],
[0.785572, 31.7757, None],
[0.905521, 33.0825, None],
[1.03659, 33.4082, None],
# [1.03659, 33.1524, None],
])	

jpeg_tic_tran_adapter_lw = RD_Curve([	
[0.326589, 27.5908, None],
[0.659793, 30.6733, None],
[0.905521, 32.9255, None],
])


jpeg_hp_adatrans = RD_Curve([
[0.3266, 27.68, None],
[0.5083, 29.66, None],
[0.6598, 30.77, None],
[0.7856, 31.36, None],
[0.9055, 32.05, None],
[1.037, 32.87, None],
])

jpeg_hp_adatrans_sfma = RD_Curve([
[0.3266, 27.96, None],
[0.5083, 30.21, None],
[0.6598, 31.09, None],
[0.7856, 31.63, None],
[0.9055, 32.34, None],
[1.037, 33.17, None],
])


jpeg_cheng_adatrans = RD_Curve([
[0.326589, 27.0546, None],
[0.508269, 28.5648, None],
[0.659793, 28.9848, None],
[0.785572, 30.8639, None],
[0.905521, 27.7707, None],
[1.03659, 30.9829, None],
])
	
jpeg_cheng_adatrans_sfma = RD_Curve([
[0.326589, 27.7765, None],
[0.508269, 29.2633, None],
[0.659793, 29.8649, None],
[0.785572, 31.432, None],
[0.905521, 32.0761, None],
[1.03659, 32.0935, None],
])

jpeg_hp_2enc = RD_Curve([
[0.326589, 26.4132, None],
[0.508269, 28.3966, None],
[0.659793, 29.9057, None],
[0.785572, 31.2056, None],
[0.905521, 32.1664, None],
[1.03659, 33.0815, None],
])

jpeg_tic_2enc = RD_Curve([
[0.326589, 26.7497, None],
[0.508269, 28.7342, None],
[0.659793, 30.1354, None],
[0.785572, 31.343, None],
[0.905521, 32.3534, None],
[1.03659, 33.1569, None],
])

##################################
########### VTM -> TIC ############
##################################

vtm_23_10 = RD_Curve([
[0.112169, 28.4281, None],
[0.212227, 30.5421, None],
[0.377583, 32.8401, None],
[0.554961, 34.6031, None],
[0.784195, 36.3268, None],
[1.072657, 37.9341, None],
])



###################################
########### JPEGAI ###############
###################################

jpegai = RD_Curve([[0.09531572129991318, 26.184484, 0.9184460962812105],
 [0.4552400377061632, 31.49105, 0.975805809100469],
 [1.001610649956597,  35.50963, 0.9898376986384392],
 [1.2043151855468748, 36.27797, 0.9920239125688871]
])


twiceenc_test_tic_hp = RD_Curve([
[0.109338,26.4607, None],
[0.172917, 27.8973, None],
[0.260593,29.4276, None],
[0.39732, 31.0925, None],
[0.569107,32.7285, None],
[0.812672, 34.6914, None],
[1.11643,36.5909, None],
[1.49753, 38.6329, None],
])


twiceenc_test_hp_tic = RD_Curve([
[0.0883731, 26.4184, None],
[0.142329, 27.8672, None],
[0.225722, 29.4082, None],
[0.352689, 31.1017, None],
[0.533839, 32.8109, None],
[0.800907, 34.7874, None],
[1.11829, 36.7134, None],
[1.49549, 38.6736, None],
])




##################################################################################################
##################################### CLIC 2024 #################################################
##################################################################################################

hp_clic = RD_Curve([
[0.105584,30.3959, None],
[0.148057,31.7402, None],
[0.205535,33.2118, None],
[0.286425, 34.5478, None],
[0.402315, 35.6706, None],
[0.571891, 36.8736, None],
])

tic_clic = RD_Curve([
[0.0899589, 31.3665, None],
[0.125711, 32.5684, None],
[0.173432, 33.7608, None],
[0.241792, 34.8968, None],
[0.352449, 35.9626, None],
[0.524865, 37.0715, None],
])

hp_tic_clic_retrain = RD_Curve([
[0.105584, 30.679, None],
[0.148057, 32.0776, None],
[0.205535, 33.2926, None],
[0.286425, 34.6309, None],
[0.571891, 37.0908, None],
])

hp_tic_clic_2enc = RD_Curve([
[0.105584, 29.4126, None],
[0.148057, 30.7308, None],
[0.205535, 32.0874, None],
[0.286425, 33.4325, None],
[0.402315,34.5348, None],
[0.571891, 35.693, None],
])


hp_tic_clic_tran_adapter = RD_Curve([
[0.105584, 30.4179, None],
[0.148057, 31.7313, None],
[0.205535, 32.7848, None],
[0.286425, 33.7614, None],
[0.402315, 35.4201, None],
[0.571891, 36.2668, None],
])

hp_tic_clic_tran_adapter_sfma = RD_Curve([
[0.105584, 30.1953, None],
[0.148057, 32.0988, None],
[0.205535, 33.3525, None],
[0.286425, 34.5211, None],
[0.402315, 35.8424, None],
[0.571891, 36.6686, None],
])

hp_tic_clic_tran_adapter_encsfma = RD_Curve([
[0.0956196, 29.1704, None],
[0.134477, 31.1879, None],
# [0.182955, 31.7292, None],
[0.183105, 32.3543, None],
[0.248324, 33.8469, None],
# [0.360564, 34.1596, None],
[0.365222, 35.1707, None],
[0.505603, 36.3868, None],
])


tic_hp_clic_2enc = RD_Curve([
[0.0899589,29.1834, None],
[0.125711, 30.4942, None],
[0.173432, 31.9416, None],
[0.241792, 33.2955, None],
[0.352449, 34.4065, None],
[0.524865, 35.5936, None],
])

tic_hp_clic_tran_adapter_sfma = RD_Curve([
[0.0899589, 30.6055, None],
[0.125711, 31.6654, None],
[0.173432, 32.7893, None],
[0.241792, 33.8229, None],
[0.524865, 36.2159, None],
])

tic_hp_clic_tran_adapter_encsfma = RD_Curve([
[0.0896955, 30.8946, None],
[0.12912, 32.0292, None],
[0.180853, 33.2393, None],
[0.254764, 34.3183, None],
[0.365182, 35.5438, None],
[0.519628, 36.5005, None],
])


hp_cheng_clic_retrained = RD_Curve([
[0.105584, 30.3715 , None],
[0.148057, 30.7211, None],
[0.205535, 33.1942, None],
# [0.205535, 32.7421 , None],
[0.286425, 34.3689, None],
[0.402315, 35.7819 , None],
[0.571891, 36.8026, None],
])

hp_cheng_clic_2enc = RD_Curve([
[0.105584, 29.3752 , None],
[0.148057, 30.7174, None],
[0.205535, 32.1311, None],
[0.286425, 33.4259, None],
[0.402315, 34.5468 , None],
[0.571891, 35.7827, None],
])

hp_cheng_clic_adapter = RD_Curve([
[0.105584,30.4295, None],
[0.148057,31.4158, None],
[0.205535,32.3298, None],
[0.286425,33.8104, None],
[0.402316,34.9028, None],
[0.57189, 35.424, None],
])

hp_cheng_clic_adapter_sfma = RD_Curve([
[0.105584, 30.429 , None],
[0.148057, 31.9153 , None],
[0.205535, 33.2819 , None],
[0.286425, 34.5625, None],
[0.402315, 35.7275, None],
[0.571891, 36.6869, None],
])


hp_cheng_clic_adapter_encsfma = RD_Curve([
[0.0999139, 27.6847, None],
[0.142075, 31.388, None],
[0.188505, 32.6201 , None],
[0.267008, 34.0013 , None],
[0.359809, 35.1373 , None],
[0.489053, 35.8635 , None],
])


tic_cheng_clic_2enc = RD_Curve([
[0.0899589, 29.885, None],
[0.125711,  31.1425, None],
[0.173432, 32.3277, None],
[0.241792, 33.5945, None],
[0.352449, 34.6454, None],
[0.524865, 35.7927, None],
])


tic_cheng_clic_retrained = RD_Curve([
[0.125711, 32.2943, None],
[0.173432, 33.4819, None],
[0.241792, 34.6242, None],
[0.352449, 35.7654, None],
[0.524865, 36.6735, None],
])

tic_cheng_clic_adapter = RD_Curve([
[0.0899589, 30.7166, None],
[0.125711, 31.6548, None],
[0.173432, 32.78, None],
[0.241792, 34.0535, None],
[0.524865, 36.0728, None],
])


tic_cheng_clic_adapter_encsfma = RD_Curve([
[0.0903561, 31.2829, None],
[0.126494, 32.4051, None],
[0.169436, 33.4249, None],
[0.247216, 34.5694, None],
[0.342541, 35.5811, None],
[0.479954, 36.4583, None],
])



jpeg_clic = RD_Curve([
[0.26749,  28.8716, None],
[0.380627, 31.5931, None],
[0.478936, 32.937, None],
[0.563802, 33.7746, None],
[0.647226, 34.3864, None],
[0.738471, 34.9042, None],
])

jpeg_tic_clic_2enc = RD_Curve([
[0.26749, 29.1152, None],
[0.380627, 31.3496, None],
[0.478936, 32.6016, None],
[0.563802, 33.5877, None],
[0.647226, 34.3306, None],
[0.738471, 34.9909, None],
])
	
jpeg_tic_clic_tran_adapter = RD_Curve([
[0.26749, 30.7319, None],
[0.380627, 33.025, None],
[0.478936, 33.7609, None],
[0.563802, 34.5678, None],
[0.647226, 35.4526, None],
[0.738471, 35.7945, None],
])

jpeg_tic_clic_tran_adapter_sfma = RD_Curve([
[0.26749, 31.0856, None],
[0.380627, 33.5046, None],
[0.478936, 34.5489, None],
[0.563802, 35.2918, None],
[0.647226, 35.8611, None],
[0.738471, 36.2281, None],
])

jpeg_hp_clic_tran_adapter = RD_Curve([
[0.26749, 30.1886, None],
[0.380627, 32.4329, None],
[0.478936, 33.5106, None],
[0.563802, 34.2018, None],
[0.647226, 34.7334, None],
# [0.738471, null, None],
])
	
jpeg_hp_clic_tran_adapter_sfma = RD_Curve([
[0.26749, 30.4664, None],
# [0.380627, null, None],
[0.478936, 33.9399, None],
[0.563802, 34.6173, None],
[0.647226, 34.5809, None],
# [0.738471, 27.5065, None],
])


jpeg_hp_clic_2enc = RD_Curve([  
[0.26749, 28.6393, None],
[0.380627, 30.7409, None],
[0.478936, 32.2125, None],
[0.563802, 33.3538, None],
[0.647226, 34.1347, None],
[0.738471, 34.8379, None],
])

dcolors = plt.rcParams['axes.prop_cycle'].by_key()['color']


def hp_tic_plot(mode="accuracy"):
    lw = 4.5
    ms = 12
    fig_plot = RD_Plot("Imagenet", metric="PSNR",
                        anchor=bmshj2018, fontsize=28,
                        interp='cubic', styles=['-', '--', '-.', ":"])
    # fig_plot.add_curve(bmshj2018, label='Original',style='-', marker='o')
    # fig_plot.add_curve(TIC, label='TIC',style='-',marker='o')

    # fig_plot.add_curve(hp_tic_tran_retrained, label='(2) HP->TIC (Retrained)',style='-', marker='o')
    # fig_plot.add_curve(hp_tic_tran, label='(1) HP->TIC',style='--', marker='o')

    # fig_plot.add_curve(tic_hp_tran_retrained, label='(2) TIC->HP (Retrained)',style='-', marker='o')
    # fig_plot.add_curve(tic_hp_tran, label='(1) TIC->HP',style='--', marker='o')

    fig_plot.add_curve(bmshj2018, label='Original', style='--', marker='o', width=lw, markersize=ms, color=dcolors[0])
    fig_plot.add_curve(hp_tic_tran_retrained, label='Re-training', style='-', marker='o', width=lw, markersize=ms, color=dcolors[1])
    fig_plot.add_curve(transcode_2enc_HP_TIC, label='Twice Encode', style='-', marker='o', width=lw, markersize=ms, color=dcolors[5])
    fig_plot.add_curve(hp_tic_tran_adapter, label='AdaTrans', style='-', marker='o', width=lw, markersize=ms, color=dcolors[2])
    fig_plot.add_curve(hp_tic_tran_adapter_sfma, label='AdaTrans (SFMA)', style='-', marker='o', width=lw, markersize=ms, color=dcolors[3])
    fig_plot.add_curve(hp_tic_tran_adapter_encsfma, label='AdaTrans (ENC_SFMA)', style='-', marker='o', width=lw, markersize=ms, color=dcolors[4])
    fig_plot.save_figure("hp_tic.png")


def hp_tic_clic_plot(mode="accuracy"):
    lw = 4.5
    ms = 12
    fig_plot = RD_Plot("Imagenet", metric="PSNR",
                        anchor=hp_clic, fontsize=28,
                        interp='cubic', styles=['-', '--', '-.', ":"])
    fig_plot.add_curve(hp_clic, label='Original', style='--', marker='o', width=lw, markersize=ms, color=dcolors[0])
    fig_plot.add_curve(hp_tic_clic_retrain, label='Re-training', style='-', marker='o', width=lw, markersize=ms, color=dcolors[1])
    fig_plot.add_curve(hp_tic_clic_2enc, label='Twice Encode', style='-', marker='o', width=lw, markersize=ms, color=dcolors[5])
    fig_plot.add_curve(hp_tic_clic_tran_adapter, label='AdaTrans', style='-', marker='o', width=lw, markersize=ms, color=dcolors[2])
    fig_plot.add_curve(hp_tic_clic_tran_adapter_sfma, label='AdaTrans (SFMA)', style='-', marker='o', width=lw, markersize=ms, color=dcolors[3])
    fig_plot.add_curve(hp_tic_clic_tran_adapter_encsfma, label='AdaTrans (ENC_SFMA)', style='-', marker='o', width=lw, markersize=ms, color=dcolors[4])
    fig_plot.save_figure("hp_tic_clic.png")


def hp_tic_store_plot(mode="accuracy"):
    lw = 4.5
    ms = 12
    fig_plot = RD_Plot("Imagenet", metric="PSNR",
                        anchor=bmshj2018, fontsize=32, figsize=(10,12),
                        interp='cubic', styles=['-', '--', '-.', ":"])
    fig_plot.add_curve(bmshj2018, label='Original', style='--', marker='o', width=lw, markersize=ms, color=dcolors[0])
    fig_plot.add_curve(hp_tic_tran_adapter, label='AdaTrans', style='-', marker='o', width=lw, markersize=ms, color=dcolors[2])
    fig_plot.add_curve(hp_tic_tran_adapter_store, label='AdaTrans (Store)', style='-', marker='o', width=lw, markersize=ms, color=dcolors[3])
    fig_plot.add_curve(hp_tic_tran_adapter_encode_B, label='AdaTrans (RD Opt.)', style='-', marker='o', width=lw, markersize=ms, color=dcolors[4])
    fig_plot.save_figure("hp_tic_store.png", xlog=True)

    

def store_subplot(mode="accuracy"):
    plt.figure(figsize=(20,7))
    plt.rcParams["font.family"] = "Times New Roman"
    matplotlib.rcParams.update({'font.size': 25})
    lw = 4.5
    ms = 12

    ax1 = plt.subplot(1, 2, 1)
    plt.plot(bmshj2018.bpp, bmshj2018.PSNR, label='Original', linestyle='--', marker='o', linewidth=lw, markersize=ms, color=dcolors[0])
    plt.plot(hp_tic_tran_adapter.bpp, hp_tic_tran_adapter.PSNR, label='AdaTrans', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[2])
    plt.plot(hp_tic_tran_adapter_store.bpp, hp_tic_tran_adapter_store.PSNR, label='AdaTrans (Naive store)', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[3])
    plt.plot(hp_tic_tran_adapter_encode_B.bpp, hp_tic_tran_adapter_encode_B.PSNR, label='AdaTrans (RD-Opt.)', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[4])
    plt.title('(HP, TIC)')
    plt.xlabel('BPP')
    plt.ylabel('PSNR')
    plt.grid()
    plt.xscale('log')

    plt.legend(loc='center left', bbox_to_anchor=(0.2, -0.23), fancybox=True, shadow=True, ncol=4)

    
    plt.subplot(1, 2, 2, sharey = ax1)
    plt.plot(TIC.bpp, TIC.PSNR, label='Original', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[0])
    plt.plot(transcode_adapter_v1_lossA_TIC_HP.bpp, transcode_adapter_v1_lossA_TIC_HP.PSNR, label='AdaTrans', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[2])
    plt.plot(hp_tic_tran_adapter_store.bpp, hp_tic_tran_adapter_store.PSNR, label='AdaTrans (Store)', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[3])
    plt.plot(tic_hp_tran_adapter_encode_B.bpp, tic_hp_tran_adapter_encode_B.PSNR, label='AdaTrans (RD Opt.)', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[4])
    # plt.plot(hp_tic_tran_adapter_skip1_sfma.bpp, hp_tic_tran_adapter_skip1_sfma.PSNR, label='AdaTrans (SFMA+DLR)', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[4])
    plt.title('(TIC, HP)')
    plt.xlabel('BPP')
    plt.grid()
    plt.xscale('log')

    plt.savefig("Store_LIC.png", bbox_inches='tight')
    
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
                        anchor=TIC, fontsize=30,
                        interp='cubic', styles=['-', '--', '-.', ":"], legend_out=True, figsize=(13,11))
    lw = 4.5
    ms = 12
    # fig_plot.add_curve(bmshj2018, label='ScaleHyperprior',style='-', marker='o')
    
    fig_plot.add_curve(TIC, label='Original', style='--', marker='o', width=lw, markersize=ms, color=dcolors[0])
    fig_plot.add_curve(tic_hp_tran_retrained, label='Re-training', style='-', marker='o', width=lw, markersize=ms, color=dcolors[1])
    fig_plot.add_curve(transcode_2enc_TIC_HP, label='Twice Encode', style='-', marker='o', width=lw, markersize=ms, color=dcolors[5])
    fig_plot.add_curve(transcode_adapter_v1_lossA_TIC_HP, label='AdaTrans', style='-', marker='o', width=lw, markersize=ms, color=dcolors[2])
    fig_plot.add_curve(transcode_adapter_v2_sfmaA_TIC_HP, label='AdaTrans (SFMA)', style='-', marker='o', width=lw, markersize=ms, color=dcolors[3])
    fig_plot.add_curve(tic_hp_tran_encsfma, label='AdaTrans (ENC_SFMA)', style='-', marker='o', width=lw, markersize=ms, color=dcolors[4])

    fig_plot.save_figure("tic_hp.png")


def tic_hp_clic_plot(mode="accuracy"):
    lw = 4.5
    ms = 12
    fig_plot = RD_Plot("Imagenet", metric="PSNR",
                        anchor=tic_clic, fontsize=28,
                        interp='cubic', styles=['-', '--', '-.', ":"])
    fig_plot.add_curve(tic_clic, label='Original', style='--', marker='o', width=lw, markersize=ms, color=dcolors[0])
    # fig_plot.add_curve(tic_hp_clic_retrain, label='Re-training', style='-', marker='o', width=lw, markersize=ms, color=dcolors[1])
    fig_plot.add_curve(tic_hp_clic_2enc, label='Twice Encode', style='-', marker='o', width=lw, markersize=ms, color=dcolors[5])
    # fig_plot.add_curve(tic_hp_clic_tran_adapter, label='AdaTrans', style='-', marker='o', width=lw, markersize=ms, color=dcolors[2])
    fig_plot.add_curve(tic_hp_clic_tran_adapter_sfma, label='AdaTrans (SFMA)', style='-', marker='o', width=lw, markersize=ms, color=dcolors[3])
    fig_plot.add_curve(tic_hp_clic_tran_adapter_encsfma, label='AdaTrans (ENC_SFMA)', style='-', marker='o', width=lw, markersize=ms, color=dcolors[4])
    fig_plot.save_figure("tic_hp_clic.png")


def tic_hp_store_plot(mode="accuracy"):
    lw = 4.5
    ms = 12
    fig_plot = RD_Plot("Imagenet", metric="PSNR",
                        anchor=bmshj2018, fontsize=32, figsize=(10,12),
                        interp='cubic', styles=['-', '--', '-.', ":"])
    fig_plot.add_curve(TIC, label='Original', style='--', marker='o', width=lw, markersize=ms, color=dcolors[0])
    fig_plot.add_curve(transcode_adapter_v1_lossA_TIC_HP, label='AdaTrans', style='-', marker='o', width=lw, markersize=ms, color=dcolors[2])
    fig_plot.add_curve(hp_tic_tran_adapter_store, label='AdaTrans (Store)', style='-', marker='o', width=lw, markersize=ms, color=dcolors[3])
    fig_plot.add_curve(tic_hp_tran_adapter_encode_B, label='AdaTrans (RD Opt.)', style='-', marker='o', width=lw, markersize=ms, color=dcolors[4])
    fig_plot.save_figure("tic_hp_store.png", xlog=True)

def hp_cheng_plot(mode="accuracy"):
    fig_plot = RD_Plot("Imagenet", metric="PSNR",
                        anchor=bmshj2018, fontsize=30,
                        interp='cubic', styles=['-', '--', '-.', ":"], legend_out=True, figsize=(13,11))
    lw = 4.5
    ms = 12
    # fig_plot.add_curve(TIC, label='TIC',style='-',marker='o')

    fig_plot.add_curve(bmshj2018, label='Original', style='--', marker='o', width=lw, markersize=ms, color=dcolors[0])
    fig_plot.add_curve(hp_cheng_tran_retrain, label='Re-training', style='-', marker='o', width=lw, markersize=ms, color=dcolors[1])
    fig_plot.add_curve(transcode_2enc_HP_CHENG, label='Twice Encode', style='-', marker='o', width=lw, markersize=ms, color=dcolors[5])
    fig_plot.add_curve(hp_cheng_tran_adapter, label='AdaTrans', style='-', marker='o', width=lw, markersize=ms, color=dcolors[2])
    fig_plot.add_curve(hp_cheng_tran_adapter_sfma_adapter, label='AdaTrans (SFMA)', style='-', marker='o', width=lw, markersize=ms, color=dcolors[3])
    fig_plot.add_curve(hp_cheng_adatrans_encsfma, label='AdaTrans (ENC_SFMA)', style='-', marker='o', width=lw, markersize=ms, color=dcolors[4])

    fig_plot.save_figure("hp_cheng.png")


def hp_cheng_clic_plot(mode="accuracy"):
    lw = 4.5
    ms = 12
    fig_plot = RD_Plot("Imagenet", metric="PSNR",
                        anchor=hp_clic, fontsize=28,
                        interp='cubic', styles=['-', '--', '-.', ":"])
    fig_plot.add_curve(hp_clic, label='Original', style='--', marker='o', width=lw, markersize=ms, color=dcolors[0])
    fig_plot.add_curve(hp_cheng_clic_retrained, label='Re-training', style='-', marker='o', width=lw, markersize=ms, color=dcolors[1])
    fig_plot.add_curve(hp_cheng_clic_2enc, label='Twice Encode', style='-', marker='o', width=lw, markersize=ms, color=dcolors[5])
    fig_plot.add_curve(hp_cheng_clic_adapter, label='AdaTrans', style='-', marker='o', width=lw, markersize=ms, color=dcolors[2])
    fig_plot.add_curve(hp_cheng_clic_adapter_sfma, label='AdaTrans (SFMA)', style='-', marker='o', width=lw, markersize=ms, color=dcolors[3])
    fig_plot.add_curve(hp_cheng_clic_adapter_encsfma, label='AdaTrans (ENC_SFMA)', style='-', marker='o', width=lw, markersize=ms, color=dcolors[4])
    fig_plot.save_figure("hp_cheng_clic.png")



def tic_cheng_plot(mode="accuracy"):
    fig_plot = RD_Plot("Imagenet", metric="PSNR",
                        anchor=TIC, fontsize=30,
                        interp='cubic', styles=['-', '--', '-.', ":"], legend_out=True, figsize=(13,11))
    lw = 4.5
    ms = 12
    # fig_plot.add_curve(TIC, label='TIC',style='-',marker='o')

    fig_plot.add_curve(TIC, label='Original', style='--', marker='o', width=lw, markersize=ms, color=dcolors[0])
    fig_plot.add_curve(tic_cheng_tran_retrain, label='Re-training', style='-', marker='o', width=lw, markersize=ms, color=dcolors[1])
    fig_plot.add_curve(transcode_2enc_TIC_CHENG, label='Twice Encode', style='-', marker='o', width=lw, markersize=ms, color=dcolors[5])
    fig_plot.add_curve(transcode_adapter_v1_lossA_TIC_CHENG, label='AdaTrans', style='-', marker='o', width=lw, markersize=ms, color=dcolors[2])
    fig_plot.add_curve(transcode_adapter_v2_sfmaA_TIC_CHENG, label='AdaTrans (SFMA)', style='-', marker='o', width=lw, markersize=ms, color=dcolors[3])
    fig_plot.add_curve(hp_cheng_adatrans_encsfma, label='AdaTrans (ENC_SFMA)', style='-', marker='o', width=lw, markersize=ms, color=dcolors[4])

    fig_plot.save_figure("tic_cheng.png")


def tic_cheng_clic_plot(mode="accuracy"):
    lw = 4.5
    ms = 12
    fig_plot = RD_Plot("Imagenet", metric="PSNR",
                        anchor=tic_clic, fontsize=28,
                        interp='cubic', styles=['-', '--', '-.', ":"])
    fig_plot.add_curve(tic_clic, label='Original', style='--', marker='o', width=lw, markersize=ms, color=dcolors[0])
    fig_plot.add_curve(tic_cheng_clic_retrained, label='Re-training', style='-', marker='o', width=lw, markersize=ms, color=dcolors[1])
    fig_plot.add_curve(tic_cheng_clic_2enc, label='Twice Encode', style='-', marker='o', width=lw, markersize=ms, color=dcolors[5])
    fig_plot.add_curve(tic_cheng_clic_adapter, label='AdaTrans', style='-', marker='o', width=lw, markersize=ms, color=dcolors[2])
    # fig_plot.add_curve(tic_cheng_clic_tran_adapter_sfma, label='AdaTrans (SFMA)', style='-', marker='o', width=lw, markersize=ms, color=dcolors[3])
    fig_plot.add_curve(tic_cheng_clic_adapter_encsfma, label='AdaTrans (ENC_SFMA)', style='-', marker='o', width=lw, markersize=ms, color=dcolors[4])
    fig_plot.save_figure("tic_cheng_clic.png")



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

    plt.plot(bmshj2018.bpp, bmshj2018.PSNR, label='Original', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[0])
    # plt.plot(twiceenc_test_hp_tic.bpp, twiceenc_test_hp_tic.PSNR, label='TwiceEncode HP-TIC', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[5])
    # plt.plot(hp_tic_tran_adapter.bpp, hp_tic_tran_adapter.PSNR, label='AdaTrans', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[2])
    plt.plot(hp_tic_tran_adapter.bpp, hp_tic_tran_adapter.PSNR, label='AdaTrans', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[2])
    plt.plot(hp_tic_tran_adapter_sfma.bpp, hp_tic_tran_adapter_sfma.PSNR, label='AdaTrans (SFMA)', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[1])
    plt.plot(hp_tic_tran_adapter_encsfma.bpp, hp_tic_tran_adapter_encsfma.PSNR, label='AdaTrans (encSFMA)', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[3])
    # plt.plot(hp_tic_tran_adapter_store.bpp, hp_tic_tran_adapter_store.PSNR, label='AdaTrans (stored, w/o RD-opt)', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[3])
    # plt.plot(hp_tic_tran_adapter_lossC_store.bpp, hp_tic_tran_adapter_lossC_store.PSNR, label='AdaTrans (stored, a. loss C)', linestyle='--', marker='o', linewidth=lw, markersize=ms, color=dcolors[2])
    # plt.plot(hp_tic_tran_adapter_sfma_store.bpp, hp_tic_tran_adapter_sfma_store.PSNR, label='AdaTrans (SFMA, stored)', linestyle='--', marker='o', linewidth=lw, markersize=ms, color=dcolors[3])
    # plt.plot(hp_tic_tran_adapter_lossC_store.bpp, hp_tic_tran_adapter_lossC_store.PSNR, label='AdaTrans (stored, a. latent loss)', linestyle='--', marker='o', linewidth=lw, markersize=ms, color=dcolors[5])
    # plt.plot(hp_tic_tran_adapter_encode_B.bpp, hp_tic_tran_adapter_encode_B.PSNR, label='AdaTrans (stored)', linestyle='--', marker='o', linewidth=lw, markersize=ms, color=dcolors[2])
    # plt.plot(hp_tic_tran_adapter_sfma_encode_B.bpp, hp_tic_tran_adapter_sfma_encode_B.PSNR, label='AdaTrans (SFMA, stored)', linestyle='--', marker='o', linewidth=lw, markersize=ms, color=dcolors[1])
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

    plt.plot(bmshj2018.bpp, bmshj2018.PSNR, label='Original', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[0])
    # plt.plot(twiceenc_test_hp_tic.bpp, twiceenc_test_hp_tic.PSNR, label='TwiceEncode HP-TIC', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[5])
    # plt.plot(hp_tic_tran_adapter.bpp, hp_tic_tran_adapter.PSNR, label='AdaTrans', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[2])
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



def jpeg_hp_plot(mode="accuracy"):
    lw = 4.5
    ms = 12
    fig_plot = RD_Plot("Imagenet", metric="PSNR",
                        anchor=jpeg, fontsize=32, figsize=(10,12),
                        interp='cubic', styles=['-', '--', '-.', ":"])

    fig_plot.add_curve(jpeg, label='JPEG Original', style='--', marker='o', width=lw, markersize=ms, color=dcolors[0])
    fig_plot.add_curve(jpeg_hp_2enc, label='2x Encode', style='-', marker='o', width=lw, markersize=ms, color=dcolors[5])
    fig_plot.add_curve(jpeg_hp_adatrans, label='AdaTrans', style='-', marker='o', width=lw, markersize=ms, color=dcolors[1])
    fig_plot.add_curve(jpeg_hp_adatrans_sfma, label='AdaTrans (SFMA)', style='-', marker='o', width=lw, markersize=ms, color=dcolors[2])
    # fig_plot.add_curve(jpeg_cheng_adatrans, label='(JPEG,Cheng)', style='-', marker='o', width=lw, markersize=ms, color=dcolors[3])
    fig_plot.save_figure("jpeg_hp.png")


def jpeg_tic_plot(mode="accuracy"):
    lw = 4.5
    ms = 12
    fig_plot = RD_Plot("Imagenet", metric="PSNR",
                        anchor=jpeg, fontsize=32, figsize=(10,12),
                        interp='cubic', styles=['-', '--', '-.', ":"])

    fig_plot.add_curve(jpeg, label='JPEG Original', style='--', marker='o', width=lw, markersize=ms, color=dcolors[0])
    fig_plot.add_curve(jpeg_tic_2enc, label='2x Encode', style='-', marker='o', width=lw, markersize=ms, color=dcolors[5])
    fig_plot.add_curve(jpeg_tic_tran_adapter, label='AdaTrans', style='-', marker='o', width=lw, markersize=ms, color=dcolors[1])
    fig_plot.add_curve(jpeg_tic_tran_adapter_sfma, label='AdaTrans (SFMA)', style='-', marker='o', width=lw, markersize=ms, color=dcolors[2])
    # fig_plot.add_curve(jpeg_cheng_adatrans_sfma, label='(JPEG,Cheng)', style='-', marker='o', width=lw, markersize=ms, color=dcolors[3])
    fig_plot.save_figure("jpeg_tic.png")
    

def jpeg_hp_clic_plot(mode="accuracy"):
    lw = 4.5
    ms = 12
    fig_plot = RD_Plot("Imagenet", metric="PSNR",
                        anchor=jpeg_clic, fontsize=32, figsize=(10,12),
                        interp='cubic', styles=['-', '--', '-.', ":"])

    fig_plot.add_curve(jpeg_clic, label='JPEG Original', style='--', marker='o', width=lw, markersize=ms, color=dcolors[0])
    fig_plot.add_curve(jpeg_hp_clic_2enc, label='2x Encode', style='-', marker='o', width=lw, markersize=ms, color=dcolors[5])
    fig_plot.add_curve(jpeg_hp_clic_tran_adapter, label='AdaTrans', style='-', marker='o', width=lw, markersize=ms, color=dcolors[1])
    fig_plot.add_curve(jpeg_hp_clic_tran_adapter_sfma, label='AdaTrans (SFMA)', style='-', marker='o', width=lw, markersize=ms, color=dcolors[2])
    # fig_plot.add_curve(jpeg_cheng_adatrans, label='(JPEG,Cheng)', style='-', marker='o', width=lw, markersize=ms, color=dcolors[3])
    fig_plot.save_figure("jpeg_hp_clic.png")

def jpeg_tic_clic_plot(mode="accuracy"):
    lw = 4.5
    ms = 12
    fig_plot = RD_Plot("Imagenet", metric="PSNR",
                        anchor=jpeg_clic, fontsize=32, figsize=(10,12),
                        interp='cubic', styles=['-', '--', '-.', ":"])

    fig_plot.add_curve(jpeg_clic, label='JPEG Original', style='--', marker='o', width=lw, markersize=ms, color=dcolors[0])
    fig_plot.add_curve(jpeg_tic_clic_2enc, label='2x Encode', style='-', marker='o', width=lw, markersize=ms, color=dcolors[5])
    fig_plot.add_curve(jpeg_tic_clic_tran_adapter, label='AdaTrans', style='-', marker='o', width=lw, markersize=ms, color=dcolors[1])
    fig_plot.add_curve(jpeg_tic_clic_tran_adapter_sfma, label='AdaTrans (SFMA)', style='-', marker='o', width=lw, markersize=ms, color=dcolors[2])
    # fig_plot.add_curve(jpeg_cheng_adatrans_sfma, label='(JPEG,Cheng)', style='-', marker='o', width=lw, markersize=ms, color=dcolors[3])
    fig_plot.save_figure("jpeg_tic_clic.png")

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
    plt.plot(bmshj2018.bpp, bmshj2018.PSNR, label='Original', linestyle='--', marker='o', linewidth=lw, markersize=ms, color=dcolors[0])
    plt.plot(hp_tic_tran_retrained.bpp, hp_tic_tran_retrained.PSNR, label='Re-training', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[1])
    plt.plot(transcode_2enc_HP_TIC.bpp, transcode_2enc_HP_TIC.PSNR, label='2x Encode', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[5])
    plt.plot(hp_tic_tran_adapter.bpp, hp_tic_tran_adapter.PSNR, label='AdaTrans', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[2])
    plt.plot(hp_tic_tran_adapter_sfma.bpp, hp_tic_tran_adapter_sfma.PSNR, label='AdaTrans (SFMA)', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[3])
    plt.plot(hp_tic_tran_adapter_encsfma.bpp, hp_tic_tran_adapter_encsfma.PSNR, label='AdaTrans (Enc_SFMA)', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[4])
    # plt.plot(hp_tic_tran_adapter_skip1_sfma.bpp, hp_tic_tran_adapter_skip1_sfma.PSNR, label='AdaTrans (SFMA+DLR)', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[4])
    # plt.plot(hp_tic_tran_adapter_4x.bpp, hp_tic_tran_adapter_4x.PSNR, label='AdaTrans (4x)', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[5])
    plt.title('(HP, TIC)')
    plt.xlabel('BPP')
    plt.ylabel('PSNR')
    plt.grid()

    plt.legend(loc='center left', bbox_to_anchor=(-0.3, -0.175), fancybox=True, shadow=True, ncol=6)

    
    plt.subplot(1, 4, 2, sharey = ax1)
    plt.plot(TIC.bpp, TIC.PSNR, label='Original', linestyle='--', marker='o', linewidth=lw, markersize=ms, color=dcolors[0])
    plt.plot(tic_hp_tran_retrained.bpp, tic_hp_tran_retrained.PSNR, label='Retrained', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[1])
    plt.plot(transcode_2enc_TIC_HP.bpp, transcode_2enc_TIC_HP.PSNR, label='Twice Encode', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[5])
    plt.plot(transcode_adapter_v1_lossA_TIC_HP.bpp, transcode_adapter_v1_lossA_TIC_HP.PSNR, label='AdaTrans', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[2])
    plt.plot(transcode_adapter_v2_sfmaA_TIC_HP.bpp, transcode_adapter_v2_sfmaA_TIC_HP.PSNR, label='AdaTrans (SFMA)', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[3])
    plt.plot(tic_hp_tran_encsfma.bpp, tic_hp_tran_encsfma.PSNR, label='AdaTrans (ENC_SFMA)', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[4])
    # plt.plot(hp_tic_tran_adapter_skip1_sfma.bpp, hp_tic_tran_adapter_skip1_sfma.PSNR, label='AdaTrans (SFMA+DLR)', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[4])
    plt.title('(TIC, HP)')
    plt.xlabel('BPP')
    plt.grid()

    plt.subplot(1, 4, 3, sharey = ax1)
    plt.plot(bmshj2018.bpp, bmshj2018.PSNR, label='Original', linestyle='--', marker='o', linewidth=lw, markersize=ms, color=dcolors[0])
    plt.plot(hp_cheng_tran_retrain.bpp, hp_cheng_tran_retrain.PSNR, label='Retrained', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[1])
    plt.plot(transcode_2enc_HP_CHENG.bpp, transcode_2enc_HP_CHENG.PSNR, label='Twice Encode', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[5])
    plt.plot(hp_cheng_tran_adapter.bpp, hp_cheng_tran_adapter.PSNR, label='AdaTrans', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[2])
    plt.plot(hp_cheng_tran_adapter_sfma_adapter.bpp, hp_cheng_tran_adapter_sfma_adapter.PSNR, label='AdaTrans (SFMA)', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[3])
    plt.plot(hp_cheng_adatrans_encsfma.bpp, hp_cheng_adatrans_encsfma.PSNR, label='AdaTrans (ENC_SFMA)', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[4])
    # plt.plot(hp_cheng_tran_adapter_sfma_adapter_skip1.bpp, hp_cheng_tran_adapter_sfma_adapter_skip1.PSNR, label='AdaTrans (SFMA+DLR)', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[4])
    plt.title('(HP, Cheng)')
    plt.xlabel('BPP')
    plt.grid()


    plt.subplot(1, 4, 4, sharey = ax1)
    plt.plot(TIC.bpp, TIC.PSNR, label='Original', linestyle='--', marker='o', linewidth=lw, markersize=ms, color=dcolors[0])
    plt.plot(tic_cheng_tran_retrain.bpp, tic_cheng_tran_retrain.PSNR, label='Retrained', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[1])
    plt.plot(transcode_2enc_TIC_CHENG.bpp, transcode_2enc_TIC_CHENG.PSNR, label='Twice Encode', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[5])
    plt.plot(transcode_adapter_v1_lossA_TIC_CHENG.bpp, transcode_adapter_v1_lossA_TIC_CHENG.PSNR, label='AdaTrans', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[2])
    plt.plot(transcode_adapter_v2_sfmaA_TIC_CHENG.bpp, transcode_adapter_v2_sfmaA_TIC_CHENG.PSNR, label='AdaTrans (SFMA)', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[3])
    plt.plot(tic_cheng_adatrans_encsfma.bpp, tic_cheng_adatrans_encsfma.PSNR, label='AdaTrans (ENC_SFMA)', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[4])
    # plt.plot(transcode_adapter_v2_1m_SFMA_skip_TIC_CHENG.bpp, transcode_adapter_v2_1m_SFMA_skip_TIC_CHENG.PSNR, label='AdaTrans (SFMA+DLR)', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[4])
    plt.title('(TIC, Cheng)')
    plt.xlabel('BPP')
    plt.grid()
    # plt.legend()

    plt.savefig("Kodak_LIC.png", bbox_inches='tight')


def paper_subplot_6_clic():
    plt.figure(figsize=(25,9))
    plt.rcParams["font.family"] = "Times New Roman"
    matplotlib.rcParams.update({'font.size': 25})
    lw = 4.5
    ms = 12

    ax1 = plt.subplot(1, 4, 1)
    plt.plot(hp_clic.bpp, hp_clic.PSNR, label='Original', linestyle='--', marker='o', linewidth=lw, markersize=ms, color=dcolors[0])
    plt.plot(hp_tic_clic_retrain.bpp, hp_tic_clic_retrain.PSNR, label='Re-training', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[1])
    plt.plot(hp_tic_clic_2enc.bpp, hp_tic_clic_2enc.PSNR, label='2x Encode', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[5])
    plt.plot(hp_tic_clic_tran_adapter.bpp, hp_tic_clic_tran_adapter.PSNR, label='AdaTrans', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[2])
    plt.plot(hp_tic_clic_tran_adapter_sfma.bpp, hp_tic_clic_tran_adapter_sfma.PSNR, label='AdaTrans (SFMA)', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[3])
    plt.plot(hp_tic_clic_tran_adapter_encsfma.bpp, hp_tic_clic_tran_adapter_encsfma.PSNR, label='AdaTrans (Enc_SFMA)', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[4])
    # plt.plot(hp_tic_tran_adapter_skip1_sfma.bpp, hp_tic_tran_adapter_skip1_sfma.PSNR, label='AdaTrans (SFMA+DLR)', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[4])
    # plt.plot(hp_tic_tran_adapter_4x.bpp, hp_tic_tran_adapter_4x.PSNR, label='AdaTrans (4x)', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[5])
    plt.title('(HP, TIC)')
    plt.xlabel('BPP')
    plt.ylabel('PSNR')
    plt.grid()

    plt.legend(loc='center left', bbox_to_anchor=(-0.3, -0.175), fancybox=True, shadow=True, ncol=6)

    
    plt.subplot(1, 4, 2, sharey = ax1)
    plt.plot(tic_clic.bpp, tic_clic.PSNR, label='Original', linestyle='--', marker='o', linewidth=lw, markersize=ms, color=dcolors[0])
    plt.plot(tic_hp_clic_2enc.bpp, tic_hp_clic_2enc.PSNR, label='2x Encode', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[5])
    # plt.plot(tic_hp_tran_retrained.bpp, tic_hp_tran_retrained.PSNR, label='Retrained', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[1])
    # plt.plot(transcode_2enc_TIC_HP.bpp, transcode_2enc_TIC_HP.PSNR, label='Twice Encode', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[5])
    # plt.plot(transcode_adapter_v1_lossA_TIC_HP.bpp, transcode_adapter_v1_lossA_TIC_HP.PSNR, label='AdaTrans', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[2])
    plt.plot(tic_hp_clic_tran_adapter_sfma.bpp, tic_hp_clic_tran_adapter_sfma.PSNR, label='AdaTrans (SFMA)', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[3])
    plt.plot(tic_hp_clic_tran_adapter_encsfma.bpp, tic_hp_clic_tran_adapter_encsfma.PSNR, label='AdaTrans (ENC_SFMA)', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[4])
    # plt.plot(hp_tic_tran_adapter_skip1_sfma.bpp, hp_tic_tran_adapter_skip1_sfma.PSNR, label='AdaTrans (SFMA+DLR)', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[4])
    plt.title('(TIC, HP)')
    plt.xlabel('BPP')
    plt.grid()

    plt.subplot(1, 4, 3, sharey = ax1)
    plt.plot(hp_clic.bpp, hp_clic.PSNR, label='Original', linestyle='--', marker='o', linewidth=lw, markersize=ms, color=dcolors[0])
    plt.plot(hp_cheng_clic_retrained.bpp, hp_cheng_clic_retrained.PSNR, label='Retrained', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[1])
    plt.plot(hp_cheng_clic_2enc.bpp, hp_cheng_clic_2enc.PSNR, label='2x Encode', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[5])
    plt.plot(hp_cheng_clic_adapter.bpp, hp_cheng_clic_adapter.PSNR, label='AdaTrans', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[2])
    plt.plot(hp_cheng_clic_adapter_sfma.bpp, hp_cheng_clic_adapter_sfma.PSNR, label='AdaTrans (SFMA)', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[3])
    plt.plot(hp_cheng_clic_adapter_encsfma.bpp, hp_cheng_clic_adapter_encsfma.PSNR, label='AdaTrans (ENC_SFMA)', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[4])
    # plt.plot(hp_cheng_tran_adapter_sfma_adapter_skip1.bpp, hp_cheng_tran_adapter_sfma_adapter_skip1.PSNR, label='AdaTrans (SFMA+DLR)', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[4])
    plt.title('(HP, Cheng)')
    plt.xlabel('BPP')
    plt.grid()


    plt.subplot(1, 4, 4, sharey = ax1)
    plt.plot(tic_clic.bpp, tic_clic.PSNR, label='Original', linestyle='--', marker='o', linewidth=lw, markersize=ms, color=dcolors[0])
    plt.plot(tic_cheng_clic_2enc.bpp, tic_cheng_clic_2enc.PSNR, label='2x Encode', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[5])
    plt.plot(tic_cheng_clic_retrained.bpp, tic_cheng_clic_retrained.PSNR, label='Retrained', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[1])
    # plt.plot(transcode_2enc_TIC_CHENG.bpp, transcode_2enc_TIC_CHENG.PSNR, label='Twice Encode', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[5])
    # plt.plot(transcode_adapter_v1_lossA_TIC_CHENG.bpp, transcode_adapter_v1_lossA_TIC_CHENG.PSNR, label='AdaTrans', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[2])
    # plt.plot(transcode_adapter_v2_sfmaA_TIC_CHENG.bpp, transcode_adapter_v2_sfmaA_TIC_CHENG.PSNR, label='AdaTrans (SFMA)', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[3])
    plt.plot(tic_cheng_clic_adapter.bpp, tic_cheng_clic_adapter.PSNR, label='AdaTrans', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[2])
    plt.plot(tic_cheng_clic_adapter_encsfma.bpp, tic_cheng_clic_adapter_encsfma.PSNR, label='AdaTrans (ENC_SFMA)', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[4])
    # plt.plot(transcode_adapter_v2_1m_SFMA_skip_TIC_CHENG.bpp, transcode_adapter_v2_1m_SFMA_skip_TIC_CHENG.PSNR, label='AdaTrans (SFMA+DLR)', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[4])
    plt.title('(TIC, Cheng)')
    plt.xlabel('BPP')
    plt.grid()
    # plt.legend()

    plt.savefig("CLIC_LIC.png", bbox_inches='tight')




def jpeg_subplot_6():
    plt.figure(figsize=(25,9))
    plt.rcParams["font.family"] = "Times New Roman"
    matplotlib.rcParams.update({'font.size': 25})
    lw = 4.5
    ms = 12

    ax1 = plt.subplot(1, 4, 1)
    plt.plot(jpeg.bpp, jpeg.PSNR, label='JPEG Original', linestyle='--', marker='o', linewidth=lw, markersize=ms, color=dcolors[0])
    plt.plot(jpeg_hp_2enc.bpp, jpeg_hp_2enc.PSNR, label='2x Encode', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[5])
    plt.plot(jpeg_hp_adatrans.bpp, jpeg_hp_adatrans.PSNR, label='AdaTrans', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[2])
    plt.plot(jpeg_hp_adatrans_sfma.bpp, jpeg_hp_adatrans_sfma.PSNR, label='AdaTrans (SFMA)', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[3])
    plt.title('(JPEG, HP) Kodak')
    plt.xlabel('BPP')
    plt.ylabel('PSNR')
    plt.grid()

    plt.legend(loc='center left', bbox_to_anchor=(0.5, -0.175), fancybox=True, shadow=True, ncol=6)

    
    plt.subplot(1, 4, 2, sharey = ax1)
    plt.plot(jpeg.bpp, jpeg.PSNR, label='JPEG Original', linestyle='--', marker='o', linewidth=lw, markersize=ms, color=dcolors[0])
    plt.plot(jpeg_tic_2enc.bpp, jpeg_tic_2enc.PSNR, label='2x Encode', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[5])
    plt.plot(jpeg_tic_tran_adapter.bpp, jpeg_tic_tran_adapter.PSNR, label='AdaTrans', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[2])
    plt.plot(jpeg_tic_tran_adapter_sfma.bpp, jpeg_tic_tran_adapter_sfma.PSNR, label='AdaTrans (SFMA)', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[3])
    # plt.plot(hp_tic_tran_adapter_skip1_sfma.bpp, hp_tic_tran_adapter_skip1_sfma.PSNR, label='AdaTrans (SFMA+DLR)', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[4])
    plt.title('(JPEG, TIC) Kodak')
    plt.xlabel('BPP')
    plt.grid()

    plt.subplot(1, 4, 3, sharey = ax1)
    plt.plot(jpeg_clic.bpp, jpeg_clic.PSNR, label='JPEG Original', linestyle='--', marker='o', linewidth=lw, markersize=ms, color=dcolors[0])
    plt.plot(jpeg_hp_clic_2enc.bpp, jpeg_hp_clic_2enc.PSNR, label='2x Encode', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[5])
    plt.plot(jpeg_hp_clic_tran_adapter.bpp, jpeg_hp_clic_tran_adapter.PSNR, label='AdaTrans', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[2])
    plt.plot(jpeg_hp_clic_tran_adapter_sfma.bpp, jpeg_hp_clic_tran_adapter_sfma.PSNR, label='AdaTrans (SFMA)', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[3])
    # plt.plot(hp_cheng_tran_adapter_sfma_adapter_skip1.bpp, hp_cheng_tran_adapter_sfma_adapter_skip1.PSNR, label='AdaTrans (SFMA+DLR)', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[4])
    plt.title('(JPEG, HP) CLIC')
    plt.xlabel('BPP')
    plt.grid()


    plt.subplot(1, 4, 4, sharey = ax1)
    plt.plot(jpeg_clic.bpp, jpeg_clic.PSNR, label='JPEG Original', linestyle='--', marker='o', linewidth=lw, markersize=ms, color=dcolors[0])
    plt.plot(jpeg_tic_clic_2enc.bpp, jpeg_tic_clic_2enc.PSNR, label='2x Encode', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[5])
    plt.plot(jpeg_tic_clic_tran_adapter.bpp, jpeg_tic_clic_tran_adapter.PSNR, label='AdaTrans', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[2])
    plt.plot(jpeg_tic_clic_tran_adapter_sfma.bpp, jpeg_tic_clic_tran_adapter_sfma.PSNR, label='AdaTrans (SFMA)', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[3])
    # plt.plot(transcode_adapter_v2_1m_SFMA_skip_TIC_CHENG.bpp, transcode_adapter_v2_1m_SFMA_skip_TIC_CHENG.PSNR, label='AdaTrans (SFMA+DLR)', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[4])
    plt.title('(JPEG, TIC) CLIC')
    plt.xlabel('BPP')
    plt.grid()
    # plt.legend()

    plt.savefig("BOTH_JPEG.png", bbox_inches='tight')



def paper_subplot_ablation():
    plt.figure(figsize=(13,7))
    plt.rcParams["font.family"] = "Times New Roman"
    matplotlib.rcParams.update({'font.size': 23})
    lw = 4.5
    ms = 12

    # ax1 = plt.subplot(1, 2, 1)
    # plt.plot(transcode_adapter_v1_lossA_TIC_HP.bpp, transcode_adapter_v1_lossA_TIC_HP.PSNR, label='AdaTrans', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[2])
    # plt.plot(transcode_adapter_v1_4m_lossA_TIC_HP.bpp, transcode_adapter_v1_4m_lossA_TIC_HP.PSNR, label='AdaTrans (4x)', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[5])
    # plt.plot(transcode_adapter_v2_sfmaA_TIC_HP.bpp, transcode_adapter_v2_sfmaA_TIC_HP.PSNR, label='AdaTrans (SFMA)', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[3])
    # plt.title('(TIC, HP)')
    # plt.xlabel('BPP')
    # plt.ylabel('PSNR')
    # plt.grid()
    # plt.legend(loc='center left', bbox_to_anchor=(-0.27, -0.185), fancybox=True, shadow=True, ncol=3)

    ax1 = plt.subplot(1, 2, 1)
    # plt.plot(hp_tic_tran_retrained.bpp, hp_tic_tran_retrained.PSNR, label='Re-training', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[1])
    plt.plot(hp_tic_tran_adapter.bpp, hp_tic_tran_adapter.PSNR, label='AdaTrans', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[2])
    plt.plot(hp_tic_tran_adapter_sfma.bpp, hp_tic_tran_adapter_sfma.PSNR, label='AdaTrans (SFMA)', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[3])
    # plt.plot(hp_tic_tran_adapter_skip1_sfma.bpp, hp_tic_tran_adapter_skip1_sfma.PSNR, label='AdaTrans (SFMA+DLR)', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[4])
    plt.plot(hp_tic_tran_adapter_4x.bpp, hp_tic_tran_adapter_4x.PSNR, label='AdaTrans (4x)', linestyle='-', marker='o', linewidth=lw, markersize=ms, color=dcolors[5])
    plt.title('(HP, TIC)')
    plt.xlabel('BPP')
    plt.ylabel('PSNR')
    plt.grid()
    plt.legend(loc='center left', bbox_to_anchor=(0, -0.185), fancybox=True, shadow=True, ncol=3)

    plt.subplot(1, 2, 2, sharey = ax1)
    # plt.plot(TIC.bpp, TIC.PSNR, label='Original', linestyle='--', marker='o', linewidth=lw, markersize=ms, color=dcolors[0])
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
    
    # paper_subplot()
    hp_tic_plot()
    print('====================')
    tic_hp_plot()
    print('====================')
    hp_cheng_plot()
    print('====================')
    tic_cheng_plot()


    store_subplot()
    # print('====================')
    # print('====================')
    # hp_tic_store_plot()
    # print('====================')
    # tic_hp_store_plot()
    # print('====================')
    # print('====================')

    
    hp_tic_clic_plot()
    print('====================')
    tic_hp_clic_plot()
    print('====================')
    hp_cheng_clic_plot()
    print('====================')
    tic_cheng_clic_plot()


    
    print('====================')
    print('====================')

    paper_subplot_6()
    paper_subplot_6_clic()
    # paper_subplot_ablation()

    # zoom_plot()
    # tic_hp_plot()
    # hp_cheng_plot()
    # tic_cheng_plot()
    # cheng_hp_plot()
    # cheng_tic_plot()

    print('====================')
    print('====================')
    jpeg_hp_plot()
    print('====================')
    jpeg_tic_plot()
    print('====================')
    jpeg_hp_clic_plot()
    print('====================')
    jpeg_tic_clic_plot()


    jpeg_subplot_6()



    # cheng_plot()
    # zoomin_plot()
    # store_plot()
    # store_plot_2()