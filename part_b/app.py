"""Australian household energy assistant, student 3170205."""
import os  # Read mode overrides from the sidebar.
from pathlib import Path  # Keep paths independent of the launch folder.
import streamlit as st  # Draw the chat interface.
from src.common import ROOT, ACTIVE_GOLD_PATH, read_json, settings, fingerprint  # Share saved app settings.
from src.ollama_client import OllamaClient, MissingRecording  # Use only local models or genuine recordings.
from src.retrieval import SearchIndex, make_collection  # Reuse evaluated retrieval.
from src.answers import EnergyAssistant  # Reuse the evaluated answer path.
st.set_page_config(page_title='Household Energy | 3170205', page_icon='💡', layout='wide')  # Set the page title once.
st.title('Australian Household Energy Q&A')  # Keep the interface simple.
st.caption('Student 3170205 · Six government publications on household energy')  # Identify the project and source scope.
with st.sidebar:  # Keep this operation within its context.
    st.header('Settings')  # Keep deployment settings out of the main conversation.
    recorded = st.toggle('Replay mode', value=settings()['recorded'])  # Allow live or recorded requests.
    st.caption('Replay uses saved Ollama replies for recorded questions and conversation histories.')  # Explain the replay limit plainly.
    if st.button('Clear conversation'):  # Reset the displayed history and demo position.
        st.session_state.messages = []  # Start a fresh three-turn context.
        st.session_state.demo_step = 0  # Restart the recorded conversation too.
        st.rerun()  # Refresh the chat display.
    demo_path = ROOT / 'replay/demo_conversation.json'  # Use the optional genuine conversation recording when it exists.
    if demo_path.exists() and st.button('Next recorded demo message'):  # Advance only when a saved demo is available.
        demo = read_json(demo_path)  # Use only genuine recorded conversations.
        step = st.session_state.get('demo_step', 0)  # Track the selected demo sequence.
        if step == 0:  # Start the demo with an empty history.
            st.session_state.messages = []  # Begin with the recorded empty history.
        if step < len(demo):  # Load the next recorded question when available.
            st.session_state.pending = demo[step]['question']  # Use the next history-matched recording.
            st.session_state.demo_step = step + 1  # Advance after the button is pressed.
        else:  # Handle the alternative case.
            st.info('No further recorded demo messages. Clear the conversation to restart.')  # Do not invent extra demo output.
    if recorded:  # Show only exact questions with saved replay recordings in replay mode.
        st.subheader('Replay demonstration')  # Label the saved replay examples.
        st.caption('Run these five saved questions in replay mode. Start a new conversation before testing them.')  # Explain the replay sequence and history requirement.
        replay_questions = [
            'What proportion of an average household energy bill can hot water represent?',
            'What share of household energy use can appliances account for?',
            'What does the Australian Energy Statistics dataset measure?',
            'What fridge temperature range is recommended?',
            'Which organisation publishes the Australian Energy Statistics guide?',
        ]  # Keep the five verified replay questions separate from live examples.
        for number, example in enumerate(replay_questions, start=1):  # Create the replay-only buttons.
            if st.button(f'{number}. {example}', key=f'replay_question_{number}'):  # Send the saved question through replay mode.
                st.session_state.messages = []  # Replay recordings start with an empty history.
                st.session_state.demo_step = 0  # Reset any previous recorded conversation state.
                st.session_state.pending = example  # Use the selected replay question.
    else:  # Keep the original live demonstration sequence when replay is off.
        st.subheader('Live demonstration')  # Keep the required live test sequence visible.
        st.caption('Run these four questions in order: greeting, answerable, follow-up, then not in the documents.')  # Explain the demonstration order.
        live_demo_questions = [
            'Hello!',
            'What proportion of an average household energy bill can hot water represent?',
            'How can I reduce that?',
            'What is my exact electricity bill for next month?',
        ]  # Provide the required live demonstration cases in order.
        for number, example in enumerate(live_demo_questions, start=1):  # Create the ordered live-test buttons.
            if st.button(f'{number}. {example}', key=f'live_demo_{number}'):  # Send each test question through the normal app path.
                st.session_state.pending = example  # Use the selected question on the next app run.
        act_question = 'According to the ACT guide, how does a reverse-cycle heating system heat a home?'  # Keep the ACT live example below the required sequence.
        if st.button(act_question, key='act_example'):  # Send the ACT example through the normal app path.
            st.session_state.pending = act_question  # Use the ACT question on the next app run.
    st.subheader('Sources')  # Label the publisher links clearly.
    st.markdown('[Energy.gov.au](https://www.energy.gov.au/) · [ACT Climate Choices](https://www.climatechoices.act.gov.au/)')  # Link to the two source publishers.
    st.caption('The guides include historical advice and are not a current tariff or rebate comparison.')  # Keep time-sensitive claims in scope.
@st.cache_resource  # Apply the decorator to the function below.
def load_assistant(recorded):  # Load assistant.
    config = read_json(ROOT / 'outputs/app_config.json')  # Load the evaluated chunk and improvement choices.
    if fingerprint(read_json(ROOT / 'data/cleaned/pages.json')) != config['corpus_hash']:  # Check that the packaged corpus matches evaluation.
        raise ValueError('The corpus changed. Rerun the pipeline before using this index.')  # Do not present stale model results.
    if fingerprint(read_json(ACTIVE_GOLD_PATH)) != config['gold_hash']:  # Keep the app aligned with the active corrected references.
        raise ValueError('The active question references differ from the evaluated configuration.')  # Do not mix scores and references.
    frozen = read_json(ROOT / 'outputs/frozen_prompt.json')  # Load the production metadata provenance.
    if frozen.get('prompt_hash') != config['metadata_prompt_hash']:  # Check that the saved prompt selection is consistent.
        raise ValueError('The production metadata prompt differs from the evaluated configuration.')  # Stop on stale prompt provenance.
    client = OllamaClient(recorded=recorded)  # Use the selected mode without hidden fallbacks.
    if not recorded:  # Check model availability only in live mode.
        client.check_models()  # Check the live model's parameter limit.
    if client.config['chat_model'] != config['chat_model'] or client.config['embed_model'] != config['embed_model']:  # Reject models that differ from the evaluated configuration.
        raise ValueError('Model names differ from the evaluated configuration. Rerun the pipeline with these models first.')  # Reject incompatible embedding spaces and stale evaluation claims.
    chunks = read_json(ROOT / f'data/cleaned/indexed_{config["setting"]}.json')  # Use the indexed corpus with checked labels.
    collection = make_collection(chunks, client, f'energy_{config["setting"]}')  # Reopen the packaged Chroma index.
    return EnergyAssistant(client, SearchIndex(chunks, client, collection), method=config['method'], rewrite=config['rewrite'], filtered=config['filtered'])  # Reuse the selected production settings.
if not (ROOT / 'outputs/app_config.json').exists():  # Show preparation guidance until the live index exists.
    st.info('The documents are prepared. Run the live pipeline once to create the Nomic index, model evaluation and replay recordings.')  # Do not pretend an unbuilt model index exists.
    with st.expander('Browse prepared documents'):  # Keep this operation within its context.
        if (ROOT / 'data/cleaned/pages.json').exists():  # Offer a source preview after preparation.
            pages = read_json(ROOT / 'data/cleaned/pages.json')  # Offer useful source inspection before model setup.
            titles = list(dict.fromkeys(p['title'] for p in pages))  # Preserve source order.
            title = st.selectbox('Document', titles)  # Pick one supplied document.
            page = st.selectbox('PDF page', [p['page'] for p in pages if p['title']==title])  # Preserve PDF page numbers.
            st.write(next(p['text'] for p in pages if p['title']==title and p['page']==page))  # Show extracted text as a document preview.
    st.stop()  # Never run fake chat or fabricated replay answers.
try:  # Keep a failed external operation visible.
    assistant = load_assistant(recorded)  # Build the shared app engine once.
except Exception as error:  # Handle this specific failure.
    st.error(str(error))  # Show missing models or index problems clearly.
    st.stop()  # Keep an incomplete setup visible.
def show_result(result):  # Show result.
    st.caption(result['label'])  # Label every displayed reply.
    st.write(result['answer'])  # Display the checked response text.
    for checked in result['checks']:  # Display each verified citation.
        if checked['type'] != 'not found' and checked['known_source']:  # Show only evidence tied to a known chunk.
            source = assistant.index.lookup[checked['chunk_id']]  # Resolve trusted source fields.
            st.markdown('> ' + checked['quote'])  # Show the verified quote.
            st.markdown(f"[{source['title']}]({source['source_url']}) · PDF page {source['page']} · {checked['type']}")  # Keep citations visible after reruns.
    timing = f"Recorded model time: {result['seconds']:.2f}s · Replay time: {result['wall_seconds']:.2f}s" if result['replayed'] else f"Time: {result['wall_seconds']:.2f}s"  # Distinguish inference from playback.
    st.caption(timing)  # Report seconds beside each answer.
messages = st.session_state.setdefault('messages', [])  # Preserve the displayed conversation.
for item in messages:  # Restore the conversation on each rerun.
    with st.chat_message(item['role']):  # Keep this operation within its context.
        if item.get('result'):  # Render stored answer evidence when present.
            show_result(item['result'])  # Retain evidence and timing on previous answers.
        else:  # Handle the alternative case.
            st.write(item['content'])  # Display the user's message.
question = st.chat_input('Ask about household energy')  # Read a typed question.
question = st.session_state.pop('pending', None) or question  # Treat buttons as normal inputs.
if question:  # Process typed or example questions.
    with st.chat_message('user'):  # Keep this operation within its context.
        st.write(question)  # Display the current question.
    history = [{'role':m['role'],'content':m['content']} for m in messages[-6:]]  # Pass only the last three turns.
    with st.chat_message('assistant'):  # Keep this operation within its context.
        try:  # Keep a failed external operation visible.
            with st.spinner('Checking the documents…'):  # Keep this operation within its context.
                result = assistant.ask(question, history)  # Use the evaluated app engine.
            show_result(result)  # Display checked evidence and elapsed seconds.
            messages.extend([{'role':'user','content':question}, {'role':'assistant','content':result['answer'],'result':result}])  # Save rich results for later reruns.
        except MissingRecording:  # Handle this specific failure.
            st.info('This message and history have no recording. Start a recorded example in a new conversation, or switch to live mode.')  # Never invent an unseen response.
        except Exception as error:  # Handle this specific failure.
            st.error(f'Unable to answer: {error}')  # Keep validation and model errors visible.
