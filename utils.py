import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.metrics import classification_report

def get_submission_freq(submission_df):

    # 1. Get raw frequencies
    counts = submission_df['labels'].value_counts()
    
    # 2. Get percentages (proportions)
    percent = submission_df['labels'].value_counts(normalize=True) * 100
    
    # 3. Plot the distribution
    plt.figure(figsize=(12, 6))
    sns.set_style("whitegrid")
    
    # Create bar plot
    ax = sns.barplot(x=counts.index, y=counts.values, hue=counts.index, palette='viridis', legend=False)
    
    # Add title and labels
    plt.title('Frequency of Predicted WBC Classes', fontsize=15)
    plt.xlabel('Cell Type', fontsize=12)
    plt.ylabel('Number of Images', fontsize=12)
    
    # Add count labels on top of bars
    for p in ax.patches:
        ax.annotate(f'{int(p.get_height())}', 
                    (p.get_x() + p.get_width() / 2., p.get_height()), 
                    ha = 'center', va = 'center', 
                    xytext = (0, 9), 
                    textcoords = 'offset points')
    
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()



def get_report_df(preds, targs, vocab):
    # Get predictions and targets from the fastai interpretation object
    y_true = targs
    y_pred = preds.argmax(dim=-1)
    
    # Generate report as a dictionary
    report = classification_report(y_true, y_pred, 
                                   target_names=vocab, 
                                   output_dict=True)
    
    # Convert to DataFrame and remove 'accuracy', 'macro avg', 'weighted avg'
    df = pd.DataFrame(report).transpose()
    df = df.iloc[:-3, :] # Keep only class-level rows
    df.index.name = 'Class'
    return df.reset_index()


def plot_learner_metrics(df, title):
    # 1. Sort by support
    df_sorted = df.sort_values(by='support', ascending=False).copy()
    
    # 2. Create a new label column: "ClassName\n(n=Support)"
    df_sorted['Label'] = df_sorted.apply(lambda r: f"{r['Class']}\n(n={int(r['support'])})", axis=1)
    
    # 3. Melt for plotting (using our new 'Label' column)
    df_melted = df_sorted.melt(id_vars=['Label', 'support'], 
                               value_vars=['precision', 'recall', 'f1-score'],
                               var_name='Metric', value_name='Score')

    plt.figure(figsize=(16, 8))
    sns.set_style("whitegrid")
    
    # 4. Create the bar plot
    ax = sns.barplot(data=df_melted, x='Label', y='Score', hue='Metric')
    
    # 5. Add labels on top of bars
    for container in ax.containers:
        ax.bar_label(container, fmt='%.2f', padding=3, rotation=90, fontsize=8)

    plt.title(f"{title}", fontsize=16, pad=20)
    plt.ylim(0, 1.2) # Extra room for top labels
    plt.ylabel("Score (0.0 - 1.0)", fontsize=12)
    plt.xlabel("Class Name (Support Count)", fontsize=12)
    plt.xticks(rotation=0) # We keep it 0 or slight angle since it's multi-line
    plt.legend(bbox_to_anchor=(1.01, 1), loc='upper left', borderaxespad=0.)
    
    plt.tight_layout()
    plt.show()