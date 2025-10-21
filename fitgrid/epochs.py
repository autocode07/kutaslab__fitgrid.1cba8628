import pandas as pd
from statsmodels.formula.api import ols
from tqdm import tqdm

from .errors import FitGridError
from .fitgrid import FitGrid
from . import tools


class Epochs:
    """Container class used for storing epochs tables and exposing statsmodels.

    Parameters
    ----------
    epochs_table : pandas DataFrame
        long form dataframe containing epochs with equal indices

    Returns
    -------
    epochs : Epochs
        epochs object

    """

    def __init__(self, epochs_table):

        from . import EPOCH_ID, TIME

        if not isinstance(epochs_table, pd.DataFrame):
            raise FitGridError('epochs_table must be a Pandas DataFrame.')

        # these index columns are required for consistency checks
        assert (
            TIME in epochs_table.index.names
            and EPOCH_ID in epochs_table.index.names
        )

        # now need to only keep EPOCH_ID in index
        # this is done so that any series that we get from fits are indexed on
        # EPOCH_ID only
        levels_to_remove = set(epochs_table.index.names)
        levels_to_remove.discard(EPOCH_ID)

        # copy since we are about to modify
        self.table = epochs_table.copy()
        # remove all levels from index except EPOCH_ID
        self.table.reset_index(list(levels_to_remove), inplace=True)
        assert self.table.index.names == [EPOCH_ID]

        snapshots = self.table.groupby(TIME)

        # check that snapshots across epochs have equal index by transitivity
        prev_group = None
        for idx, cur_group in snapshots:
            if prev_group is not None:
                if not prev_group.index.equals(cur_group.index):
                    raise FitGridError(
                        f'Snapshot {idx} differs from '
                        f'previous snapshot in {EPOCH_ID} index:\n'
                        f'Current snapshot\'s indices:\n'
                        f'{cur_group.index}\n'
                        f'Previous snapshot\'s indices:\n'
                        f'{prev_group.index}'
                    )
            prev_group = cur_group

        if not prev_group.index.is_unique:
            raise FitGridError(
                f'Duplicate values in {EPOCH_ID} index not allowed:',
                tools.get_index_duplicates_table(self.table, EPOCH_ID),
            )

        self.table.reset_index(inplace=True)
        self.table.set_index([EPOCH_ID, TIME], inplace=True)
        assert self.table.index.names == [EPOCH_ID, TIME]

        self.snapshots = snapshots

    def lm(self, LHS='default', RHS=None):
        """Run ordinary least squares linear regression on the epochs.

        Parameters
        ----------
        LHS : list of str, optional
            list of channels for the left hand side of the regression formula
        RHS : str
            right hand side of the regression formula

        Returns
        -------

        grid : FitGrid
            FitGrid object containing results of the regression

        """
        from . import CHANNELS
    
        if RHS is None:
            raise FitGridError('RHS formula must be provided')
    
        # Handle default LHS
        if LHS == 'default':
            if set(CHANNELS).issubset(set(self.table.columns)):
                LHS = CHANNELS
            else:
                raise FitGridError(
                    f'Default channels {CHANNELS} missing in epochs table,'
                    ' please pass list of channels.'
                )
    
        # Validate that LHS channels exist in the data
        missing_channels = set(LHS) - set(self.table.columns)
        if missing_channels:
            raise FitGridError(f'Channels not found in data: {missing_channels}')
    
        # Dictionary to store fit results for each time point and channel
        fits = {}
    
        # Iterate through each time snapshot
        for time_point, snapshot_data in tqdm(self.snapshots, desc='Fitting models'):
            fits[time_point] = {}
        
            # Fit model for each channel in LHS
            for channel in LHS:
                # Create formula: channel ~ RHS
                formula = f'{channel} ~ {RHS}'
            
                try:
                    # Fit OLS model
                    model = ols(formula, data=snapshot_data).fit()
                    fits[time_point][channel] = model
                except Exception as e:
                    raise FitGridError(f'Failed to fit model for channel {channel} at time {time_point}: {str(e)}')
    
        # Create and return FitGrid object
        return FitGrid(fits)

    def plot_averages(self, channels=None, negative_up=True):
        """Plot grand mean averages for each channel, negative up by default.
        
        Parameters
        ----------
        channels : list of str, optional, default CHANNELS
            list of channel names to plot the averages
        negative_up : bool, optional, default True
            by convention, ERPs are plotted negative voltage up
        """

        from . import CHANNELS

        if channels is None:
            if set(CHANNELS).issubset(set(self.table.columns)):
                channels = CHANNELS
            else:
                raise FitGridError(
                    f'Default channels {CHANNELS} missing in epochs table,'
                    ' please pass list of channels or set CHANNELS.'
                )

        from . import plots

        data = self.snapshots.mean()
        plots.stripchart(data[channels], negative_up=negative_up)
