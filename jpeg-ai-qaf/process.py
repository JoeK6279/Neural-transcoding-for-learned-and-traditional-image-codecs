import pandas as pd
import re

# Read TSV file
df = pd.read_csv('/home/pc3440/chkao/LearnedTranscoding/jpeg-ai-qaf/TranscodeJPEGAI_HPsfma_summary.txt', sep='\t', header=None)

# Extract image group (kodimXX) and bitrate (001, 002, etc)
df['group'] = df[0].apply(lambda x: re.search(r'kodim(\d+)_\d+', x).group(1))
df['bitrate'] = df[0].apply(lambda x: re.search(r'kodim\d+_(\d+)', x).group(1))

# Convert columns to numeric, ignore errors for 'None'
for col in df.columns[1:-2]:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# Group by bitrate and average over all images (kodimXX)
result = df.groupby('bitrate').mean(numeric_only=True)

# Print average value of each column for each bitrate
# Remove columns at the end that are all NaN
result = result.loc[:, result.notna().any(axis=0)]
for t in result.values.tolist():
    print(t,',')